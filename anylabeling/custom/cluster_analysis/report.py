"""Export of one cluster analysis run to a self describing report folder.

The exporter writes eight files into a fresh folder and never touches
the dataset directory:

* report.json    - the complete machine readable result;
* samples.csv    - one row per sample with the nearest neighbour, the
                   class consistency numbers and the recommended action;
* clusters.csv   - one row per cluster;
* duplicates.csv - one row per duplicate group;
* issues.csv     - one row per issue (duplicate, outlier, mixed cluster,
                   new category candidate) with severity 1..3;
* summary.md     - the human readable (Chinese) health report;
* params.json    - the configuration, the model snapshot and versions;
* README.txt     - the column dictionary and the review workflow.

The folder naming is collision free: an existing non empty folder gets a
_2, _3, ... suffix, so a previous report is never overwritten.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as config_module
from .analysis import outliers as outliers_module
from .analysis import summary as summary_module
from .analysis import vectors as vectors_module
from .types import (
    SCOPE_BACKGROUND,
    SCOPE_OBJECT,
    AnalysisResult,
    ClusterInfo,
    ClusterResult,
    ExportSummary,
    OutlierHit,
    SampleSpec,
)

__all__ = [
    "CLUSTER_COLUMNS",
    "DUPLICATE_COLUMNS",
    "ISSUE_COLUMNS",
    "REPORT_FILENAMES",
    "SAMPLE_COLUMNS",
    "export_result",
]

SAMPLE_COLUMNS = (
    "sample_id",
    "scope",
    "kind",
    "image_relpath",
    "image_abs_path",
    "label",
    "shape_type",
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "image_width",
    "image_height",
    "cluster_id",
    "cluster_size",
    "cluster_purity",
    "duplicate_group",
    "duplicate_group_size",
    "nearest_sample_id",
    "nearest_sim",
    "nearest_label",
    "class_centroid_dist",
    "class_centroid_z",
    "knn_label_agreement",
    "knn_majority_label",
    "flags",
    "recommended_action",
    "low_res",
)

CLUSTER_COLUMNS = (
    "scope",
    "cluster_id",
    "size",
    "dominant_label",
    "purity",
    "entropy",
    "mean_intra_cos",
    "nearest_cluster_cos",
    "mean_centroid_dist",
    "representatives",
    "labels",
    "flags",
)

DUPLICATE_COLUMNS = (
    "scope",
    "group_id",
    "kind",
    "size",
    "cross_class",
    "min_sim",
    "max_sim",
    "representative",
    "labels",
    "members",
)

ISSUE_COLUMNS = (
    "scope",
    "issue_type",
    "severity",
    "subject_type",
    "subject_id",
    "label",
    "size",
    "message",
    "recommended_action",
)

REPORT_FILENAMES = (
    "report.json",
    "samples.csv",
    "clusters.csv",
    "duplicates.csv",
    "issues.csv",
    "summary.md",
    "params.json",
    "README.txt",
)

ACTION_DUPLICATE = "检查并删除或合并重复样本"
ACTION_MISLABEL = "复核标签：疑似错标"
ACTION_MIXED = "复核簇内标签一致性"
ACTION_OUTLIER = "复核离群样本"
ACTION_NORMAL = "正常"

ISSUE_ORDER = (
    "duplicate",
    "mislabel_suspect",
    "knn_disagree",
    "centroid_outlier",
    "mixed_cluster",
    "new_category_candidate",
)

_FLAG_LABELS = {
    "duplicate": "重复",
    "exact_duplicate": "同文件重复",
    "mixed_labels": "标签混杂",
    "new_category_candidate": "候选新类",
    "centroid_outlier": "质心离群",
    "outlier_top_pct": "类内离群",
    "knn_disagree": "近邻标签不一致",
    "mislabel_suspect": "疑似错标",
}

_OUTLIER_FLAGS = ("centroid_outlier", "outlier_top_pct", "knn_disagree")


@dataclass
class _ScopeData:
    """Analysis context of one scope used while building the tables."""

    scope: str
    samples: List[SampleSpec]
    analysis: Optional[AnalysisResult]
    options: config_module.AnalysisOptions
    clusters: Dict[int, ClusterInfo]
    duplicates: Dict[str, Tuple[int, int, str]]
    outliers: Dict[str, OutlierHit]
    nearest: Dict[str, Tuple[str, float]]
    agreement: Dict[str, Tuple[float, str]]
    centroid: Dict[str, Tuple[float, float]]


def _now_iso() -> str:
    """Return the current local time as an ISO 8601 string."""

    return datetime.datetime.now().astimezone().isoformat(
        timespec="seconds"
    )


def _app_version() -> str:
    """Return the application version, imported lazily."""

    try:
        from anylabeling.app_info import __version__
    except Exception:
        return "unknown"
    return str(__version__)


def _cell(value: Any, digits: int = 4) -> Any:
    """Return a CSV friendly scalar (empty string for missing values)."""

    if value is None:
        return ""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        return round(number, digits)
    return value


def _jsonify(value: Any) -> Any:
    """Convert dataclasses / numpy values into JSON serializable ones."""

    if is_dataclass(value) and not isinstance(value, type):
        return _jsonify(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return round(float(value), 6) if math.isfinite(value) else 0.0
    return value


def _is_inside(child: str, parent: str) -> bool:
    """Return True when child is parent or lies below parent."""

    try:
        child_key = os.path.normcase(os.path.abspath(child))
        parent_key = os.path.normcase(os.path.abspath(parent))
        common = os.path.commonpath([child_key, parent_key])
    except ValueError:
        return False
    return common == parent_key


def _prepare_out_dir(dataset_dir: str, out_dir: str) -> str:
    """Return a fresh export directory, refusing the dataset directory.

    Args:
        dataset_dir: The analyzed dataset directory (may be empty).
        out_dir: The requested export directory.

    Returns:
        The absolute directory that may be written (it already exists).

    Raises:
        ValueError: When out_dir is empty or inside the dataset dir.
    """

    requested = str(out_dir or "").strip()
    if not requested:
        raise ValueError("请选择导出目录")
    target = os.path.abspath(os.path.normpath(requested))
    if dataset_dir and _is_inside(target, str(dataset_dir)):
        raise ValueError(
            "导出目录不能位于数据目录内部，请选择其它位置：{}".format(
                target
            )
        )
    candidate = target
    suffix = 2
    while os.path.isdir(candidate) and os.listdir(candidate):
        candidate = "{}_{}".format(target, suffix)
        suffix += 1
    os.makedirs(candidate, exist_ok=True)
    return candidate


def _write_json(path: str, payload: Any) -> None:
    """Write one UTF-8 JSON document."""

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_text(path: str, text: str) -> None:
    """Write one UTF-8 text file."""

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write_csv(
    path: str, columns: Sequence[str], rows: Sequence[Dict[str, Any]]
) -> None:
    """Write one UTF-8 BOM CSV with a fixed column order."""

    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(columns), extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _analysis_for_scope(
    result: ClusterResult, scope: str
) -> Optional[AnalysisResult]:
    """Return the analysis result of one scope (None when missing)."""

    if scope == SCOPE_OBJECT:
        return result.object_analysis
    if scope == SCOPE_BACKGROUND:
        return result.background_analysis
    return None


def _run_options(result: ClusterResult) -> config_module.AnalysisOptions:
    """Return the analysis options of the run (defaults when missing)."""

    if result.config is None:
        return config_module.AnalysisOptions()
    return result.config.analysis


def _all_samples(
    result: ClusterResult,
) -> Tuple[List[SampleSpec], Optional[np.ndarray]]:
    """Return the sample list and the aligned feature matrix if present."""

    embeddings = result.embeddings
    if embeddings is not None and len(embeddings.samples):
        matrix = np.asarray(embeddings.matrix, dtype=np.float32)
        return list(embeddings.samples), matrix
    dataset = result.dataset
    if dataset is not None and dataset.samples:
        return list(dataset.samples), None
    return [], None


def _nearest_and_agreement(
    samples: Sequence[SampleSpec],
    matrix: Optional[np.ndarray],
    options: config_module.AnalysisOptions,
) -> Tuple[Dict[str, Tuple[str, float]], Dict[str, Tuple[float, str]]]:
    """Return the nearest neighbour and the kNN label agreement.

    The nearest neighbour is the first row of the same kNN graph used by
    the outlier stage.  A label agreement of -1 means not evaluated (the
    scope has less than three neighbours), and such rows stay empty in
    the CSV instead of pretending to be a perfect agreement.
    """

    nearest: Dict[str, Tuple[str, float]] = {}
    agreement: Dict[str, Tuple[float, str]] = {}
    count = len(samples)
    if matrix is None or count < 2:
        return nearest, agreement
    neighbours = max(1, min(int(options.knn_k), count - 1))
    indices, sims = vectors_module.cosine_knn(matrix, neighbours)
    labels = [str(sample.label) for sample in samples]
    for row in range(count):
        nearest_row = int(indices[row, 0])
        nearest[str(samples[row].sample_id)] = (
            str(samples[nearest_row].sample_id),
            float(sims[row, 0]),
        )
        if neighbours < 3:
            continue
        counter = Counter(
            labels[int(index)] for index in indices[row]
        )
        majority = sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        )[0][0]
        value = counter.get(labels[row], 0) / float(neighbours)
        agreement[str(samples[row].sample_id)] = (
            float(value),
            majority,
        )
    return nearest, agreement


def _build_scope_data(
    result: ClusterResult,
    scope: str,
    samples: Sequence[SampleSpec],
    matrix: Optional[np.ndarray],
    options: config_module.AnalysisOptions,
) -> _ScopeData:
    """Collect everything the tables need for one scope."""

    rows = [
        index
        for index, sample in enumerate(samples)
        if sample.scope == scope
    ]
    scope_samples = [samples[index] for index in rows]
    scope_matrix = matrix[rows] if matrix is not None else None
    analysis = _analysis_for_scope(result, scope)
    clusters: Dict[int, ClusterInfo] = {}
    duplicates: Dict[str, Tuple[int, int, str]] = {}
    outliers: Dict[str, OutlierHit] = {}
    if analysis is not None:
        for info in analysis.clusters:
            clusters[int(info.cluster_id)] = info
        for group in analysis.duplicates:
            for sample_id in group.members:
                current = duplicates.get(str(sample_id))
                if current is None or len(group.members) > current[1]:
                    duplicates[str(sample_id)] = (
                        int(group.group_id),
                        len(group.members),
                        str(group.kind),
                    )
        for hit in analysis.outliers:
            outliers[str(hit.sample_id)] = hit
    nearest: Dict[str, Tuple[str, float]] = {}
    agreement: Dict[str, Tuple[float, str]] = {}
    centroid: Dict[str, Tuple[float, float]] = {}
    if scope_matrix is not None and scope_samples:
        nearest, agreement = _nearest_and_agreement(
            scope_samples, scope_matrix, options
        )
        centroid = outliers_module.sample_centroid_stats(
            scope_samples, scope_matrix, options
        )
    return _ScopeData(
        scope=scope,
        samples=scope_samples,
        analysis=analysis,
        options=options,
        clusters=clusters,
        duplicates=duplicates,
        outliers=outliers,
        nearest=nearest,
        agreement=agreement,
        centroid=centroid,
    )


def _sample_flags(
    duplicate: Optional[Tuple[int, int, str]],
    hit: Optional[OutlierHit],
    info: Optional[ClusterInfo],
) -> List[str]:
    """Return the deduplicated flags of one sample in display order."""

    flags: List[str] = []
    if duplicate is not None:
        flags.append("duplicate")
        if duplicate[2] == "exact-file":
            flags.append("exact_duplicate")
    if hit is not None:
        flags.extend(str(item) for item in hit.flags)
    if info is not None:
        flags.extend(str(item) for item in info.flags)
    seen = set()
    ordered: List[str] = []
    for flag in flags:
        if flag in seen:
            continue
        seen.add(flag)
        ordered.append(flag)
    return ordered


def _recommended_action(flags: Sequence[str]) -> str:
    """Return the recommended action following the frozen priority."""

    if "duplicate" in flags or "exact_duplicate" in flags:
        return ACTION_DUPLICATE
    if "mislabel_suspect" in flags:
        return ACTION_MISLABEL
    if "mixed_labels" in flags:
        return ACTION_MIXED
    if any(flag in flags for flag in _OUTLIER_FLAGS):
        return ACTION_OUTLIER
    return ACTION_NORMAL


def _sample_rows(scope_data: Sequence[_ScopeData]) -> List[Dict[str, Any]]:
    """Build the samples.csv rows of every scope."""

    rows: List[Dict[str, Any]] = []
    for data in scope_data:
        cluster_of = (
            data.analysis.cluster_of if data.analysis is not None else {}
        )
        for sample in data.samples:
            sample_id = str(sample.sample_id)
            cluster_id = cluster_of.get(sample_id)
            info = (
                data.clusters.get(int(cluster_id))
                if cluster_id is not None
                else None
            )
            duplicate = data.duplicates.get(sample_id)
            hit = data.outliers.get(sample_id)
            nearest = data.nearest.get(sample_id)
            centroid = data.centroid.get(sample_id)
            agreement = data.agreement.get(sample_id)
            flags = _sample_flags(duplicate, hit, info)
            bbox = sample.bbox or (0.0, 0.0, 0.0, 0.0)
            rows.append(
                {
                    "sample_id": sample_id,
                    "scope": str(sample.scope),
                    "kind": str(sample.kind),
                    "image_relpath": str(sample.image_relpath),
                    "image_abs_path": str(sample.image_path),
                    "label": str(sample.label),
                    "shape_type": str(sample.shape_type),
                    "bbox_x0": _cell(float(bbox[0]), 2),
                    "bbox_y0": _cell(float(bbox[1]), 2),
                    "bbox_x1": _cell(float(bbox[2]), 2),
                    "bbox_y1": _cell(float(bbox[3]), 2),
                    "image_width": int(sample.width),
                    "image_height": int(sample.height),
                    "cluster_id": "" if info is None else info.cluster_id,
                    "cluster_size": "" if info is None else info.size,
                    "cluster_purity": (
                        "" if info is None else _cell(info.purity)
                    ),
                    "duplicate_group": (
                        "" if duplicate is None else duplicate[0]
                    ),
                    "duplicate_group_size": (
                        "" if duplicate is None else duplicate[1]
                    ),
                    "nearest_sample_id": (
                        "" if nearest is None else nearest[0]
                    ),
                    "nearest_sim": (
                        "" if nearest is None else _cell(nearest[1])
                    ),
                    "nearest_label": (
                        ""
                        if nearest is None
                        else str(
                            _label_of(data, nearest[0], sample.label)
                        )
                    ),
                    "class_centroid_dist": (
                        "" if centroid is None else _cell(centroid[0])
                    ),
                    "class_centroid_z": (
                        "" if centroid is None else _cell(centroid[1], 3)
                    ),
                    "knn_label_agreement": (
                        ""
                        if agreement is None or agreement[0] < 0.0
                        else _cell(agreement[0], 3)
                    ),
                    "knn_majority_label": (
                        ""
                        if agreement is None
                        or agreement[0] < 0.0
                        else agreement[1]
                    ),
                    "flags": ";".join(flags),
                    "recommended_action": _recommended_action(flags),
                    "low_res": 1 if sample.low_res else 0,
                }
            )
    return rows


def _label_of(
    data: _ScopeData, sample_id: str, fallback: str
) -> str:
    """Return the label of one sample id inside a scope."""

    for sample in data.samples:
        if sample.sample_id == sample_id:
            return str(sample.label)
    return str(fallback)


def _cluster_rows(
    scope_data: Sequence[_ScopeData],
) -> List[Dict[str, Any]]:
    """Build the clusters.csv rows of every scope."""

    rows: List[Dict[str, Any]] = []
    for data in scope_data:
        if data.analysis is None:
            continue
        for info in data.analysis.clusters:
            rows.append(
                {
                    "scope": str(info.scope),
                    "cluster_id": int(info.cluster_id),
                    "size": int(info.size),
                    "dominant_label": str(info.dominant_label),
                    "purity": _cell(info.purity),
                    "entropy": _cell(info.entropy),
                    "mean_intra_cos": _cell(info.mean_intra_cos),
                    "nearest_cluster_cos": _cell(
                        info.nearest_cluster_cos
                    ),
                    "mean_centroid_dist": _cell(
                        info.mean_centroid_dist
                    ),
                    "representatives": ";".join(info.representatives),
                    "labels": json.dumps(
                        dict(info.label_distribution),
                        ensure_ascii=False,
                    ),
                    "flags": ";".join(info.flags),
                }
            )
    return rows


def _duplicate_rows(
    scope_data: Sequence[_ScopeData],
) -> List[Dict[str, Any]]:
    """Build the duplicates.csv rows of every scope."""

    rows: List[Dict[str, Any]] = []
    for data in scope_data:
        if data.analysis is None:
            continue
        for group in data.analysis.duplicates:
            rows.append(
                {
                    "scope": str(group.scope),
                    "group_id": int(group.group_id),
                    "kind": str(group.kind),
                    "size": len(group.members),
                    "cross_class": 1 if group.cross_class else 0,
                    "min_sim": _cell(group.min_sim),
                    "max_sim": _cell(group.max_sim),
                    "representative": str(group.representative),
                    "labels": json.dumps(
                        dict(group.labels), ensure_ascii=False
                    ),
                    "members": ";".join(group.members),
                }
            )
    return rows


def _outlier_message(hit: OutlierHit, flag: str) -> str:
    """Return the Chinese issue message of one outlier flag."""

    if flag == "mislabel_suspect":
        return "疑似错标：质心离群且近邻多为「{}」".format(
            hit.knn_majority_label
        )
    if flag == "knn_disagree":
        return "近邻标签不一致：一致率 {:.0%}，近邻多数为「{}」".format(
            max(float(hit.knn_agreement), 0.0),
            hit.knn_majority_label,
        )
    if flag == "outlier_top_pct":
        return "类内距离排名靠前：稳健 z={:.2f}".format(
            float(hit.robust_z)
        )
    return "类别质心距离离群：稳健 z={:.2f}".format(float(hit.robust_z))


def _outlier_severity(flag: str) -> int:
    """Return the issue severity of one outlier flag."""

    if flag == "mislabel_suspect":
        return 3
    if flag == "knn_disagree":
        return 2
    return 1


def _issue_rows(
    scope_data: Sequence[_ScopeData],
) -> List[Dict[str, Any]]:
    """Build the issues.csv rows of every scope."""

    rows: List[Dict[str, Any]] = []
    for data in scope_data:
        if data.analysis is None:
            continue
        scope = data.scope
        for group in data.analysis.duplicates:
            if group.kind == "exact-file":
                severity = 3
            elif group.cross_class:
                severity = 2
            else:
                severity = 1
            rows.append(
                {
                    "scope": scope,
                    "issue_type": "duplicate",
                    "severity": severity,
                    "subject_type": "duplicate_group",
                    "subject_id": int(group.group_id),
                    "label": "",
                    "size": len(group.members),
                    "message": "重复/近重复组：{} 个成员（{}）".format(
                        len(group.members),
                        "同文件"
                        if group.kind == "exact-file"
                        else "特征近重复",
                    ),
                    "recommended_action": ACTION_DUPLICATE,
                }
            )
        for hit in data.analysis.outliers:
            for flag in hit.flags:
                if flag not in ISSUE_ORDER:
                    continue
                rows.append(
                    {
                        "scope": scope,
                        "issue_type": flag,
                        "severity": _outlier_severity(flag),
                        "subject_type": "sample",
                        "subject_id": str(hit.sample_id),
                        "label": str(hit.label),
                        "size": 1,
                        "message": _outlier_message(hit, flag),
                        "recommended_action": (
                            ACTION_MISLABEL
                            if flag == "mislabel_suspect"
                            else ACTION_OUTLIER
                        ),
                    }
                )
        for info in data.analysis.clusters:
            if "mixed_labels" in info.flags:
                rows.append(
                    {
                        "scope": scope,
                        "issue_type": "mixed_cluster",
                        "severity": 2,
                        "subject_type": "cluster",
                        "subject_id": int(info.cluster_id),
                        "label": str(info.dominant_label),
                        "size": int(info.size),
                        "message": (
                            "低纯度簇：{} 个样本，主标签「{}」占 "
                            "{:.0%}".format(
                                info.size,
                                info.dominant_label,
                                info.purity,
                            )
                        ),
                        "recommended_action": ACTION_MIXED,
                    }
                )
            if "new_category_candidate" in info.flags:
                rows.append(
                    {
                        "scope": scope,
                        "issue_type": "new_category_candidate",
                        "severity": 1,
                        "subject_type": "cluster",
                        "subject_id": int(info.cluster_id),
                        "label": str(info.dominant_label),
                        "size": int(info.size),
                        "message": (
                            "候选新类：{} 个样本，主标签「{}」占 "
                            "{:.0%}".format(
                                info.size,
                                info.dominant_label,
                                info.purity,
                            )
                        ),
                        "recommended_action": ACTION_MIXED,
                    }
                )
    return rows


def _dataset_payload(result: ClusterResult) -> Dict[str, Any]:
    """Build the dataset section of report.json."""

    dataset = result.dataset
    payload: Dict[str, Any] = {
        "dataset_dir": "",
        "stats": {},
        "classes": {},
        "warnings": [],
    }
    if dataset is None:
        return payload
    payload["dataset_dir"] = str(dataset.dataset_dir)
    payload["stats"] = _jsonify(asdict(dataset.stats))
    payload["classes"] = {
        str(label): int(count)
        for label, count in dict(dataset.classes).items()
    }
    payload["warnings"] = [str(item) for item in dataset.warnings]
    return payload


def _analysis_payload(
    analysis: Optional[AnalysisResult],
) -> Dict[str, Any]:
    """Build one analyses section of report.json."""

    if analysis is None:
        return {
            "metrics": {},
            "clusters": [],
            "duplicates": [],
            "outliers": [],
            "new_category_candidates": [],
        }
    return {
        "metrics": _jsonify(dict(analysis.metrics)),
        "clusters": [
            _jsonify(asdict(info)) for info in analysis.clusters
        ],
        "duplicates": [
            _jsonify(asdict(group)) for group in analysis.duplicates
        ],
        "outliers": [
            _jsonify(asdict(hit)) for hit in analysis.outliers
        ],
        "new_category_candidates": [
            int(info.cluster_id)
            for info in analysis.new_category_candidates
        ],
    }


def _config_payload(result: ClusterResult) -> Dict[str, Any]:
    """Return the configuration snapshot written to report/params."""

    config = result.config
    if config is None:
        config = config_module.ClusterConfig()
    return config_module.describe_config(config)


def _model_payload(result: ClusterResult) -> Dict[str, Any]:
    """Return the model snapshot of the run (empty when missing)."""

    if result.model is None:
        return {}
    return _jsonify(asdict(result.model))


def _report_document(
    result: ClusterResult, summary_payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Build the report.json document."""

    return {
        "schema_version": config_module.REPORT_SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "app_version": _app_version(),
        "feature_version": config_module.FEATURE_VERSION,
        "config": _config_payload(result),
        "model": _model_payload(result),
        "dataset": _dataset_payload(result),
        "analyses": {
            SCOPE_OBJECT: _analysis_payload(result.object_analysis),
            SCOPE_BACKGROUND: _analysis_payload(
                result.background_analysis
            ),
        },
        "summary": _jsonify(summary_payload),
        "timings": (
            result.timings.to_dict()
            if result.timings is not None
            else {}
        ),
    }


def _params_document(result: ClusterResult) -> Dict[str, Any]:
    """Build the params.json document."""

    return {
        "config": _config_payload(result),
        "model": _model_payload(result),
        "versions": {
            "app_version": _app_version(),
            "feature_version": config_module.FEATURE_VERSION,
            "preprocess_version": config_module.PREPROCESS_VERSION,
            "cache_schema_version": (
                config_module.CACHE_SCHEMA_VERSION
            ),
            "report_schema_version": (
                config_module.REPORT_SCHEMA_VERSION
            ),
        },
    }


def _flag_text(flags: Sequence[str]) -> str:
    """Return the Chinese display text of a flag tuple."""

    if not flags:
        return "-"
    return "、".join(_FLAG_LABELS.get(flag, flag) for flag in flags)


def _summary_markdown(
    result: ClusterResult, summary_payload: Dict[str, Any]
) -> str:
    """Build the human readable summary.md document."""

    dataset = summary_payload["dataset"]
    breakdown = summary_payload["breakdown"]
    object_samples = int(dataset["object_samples"])
    background_samples = int(dataset["background_samples"])
    model_name = "-"
    if result.model is not None:
        model_name = "{}（{} 维）".format(
            result.model.display_name, result.model.dim
        )
    dataset_dir = ""
    if result.dataset is not None:
        dataset_dir = str(result.dataset.dataset_dir or "")
    lines = [
        "# 数据集体检报告（DINOv2 聚类分析）",
        "",
        "- 生成时间：{}".format(_now_iso()),
        "- 应用版本：{}".format(_app_version()),
        "- 数据目录：{}".format(dataset_dir or "-"),
        "- 模型：{}".format(model_name),
        "- 样本总数：{}（目标级 {} / 背景整图级 {}）".format(
            object_samples + background_samples,
            object_samples,
            background_samples,
        ),
        "- 健康分：{:.1f} / 100".format(
            float(summary_payload["health_score"])
        ),
        "",
        "## 一、指标总览",
        "",
        "| 指标 | 数值 | 扣分 |",
        "| --- | --- | --- |",
        "| 重复/近重复率 | {:.1%} | {:.1f} |".format(
            breakdown["dup_rate"], breakdown["duplicate_penalty"]
        ),
        "| 离群率 | {:.1%} | {:.1f} |".format(
            breakdown["outlier_rate"], breakdown["outlier_penalty"]
        ),
        "| 疑似错标率 | {:.1%} | {:.1f} |".format(
            breakdown["mislabel_rate"], breakdown["mislabel_penalty"]
        ),
        "| 平均纯度 | {:.1%} | {:.1f} |".format(
            breakdown["purity_mean"], breakdown["impurity_penalty"]
        ),
        "",
    ]
    sections = (
        ("object", "二、目标级（逐目标裁剪）"),
        ("background", "三、背景整图级（无目标整图）"),
    )
    analyses = {
        "object": result.object_analysis,
        "background": result.background_analysis,
    }
    for key, title in sections:
        section = summary_payload[key]
        analysis = analyses[key]
        lines.append("## {}".format(title))
        lines.append("")
        lines.append(
            "- 样本：{}；簇：{}；重复组：{}（重复率 {:.1%}）".format(
                section["sample_count"],
                section["cluster_count"],
                section["dup_groups"],
                section["dup_rate"],
            )
        )
        lines.append(
            "- 平均纯度：{:.1%}；离群：{}；疑似错标：{}".format(
                section["purity_mean"],
                section["outlier_count"],
                section["mislabel_count"],
            )
        )
        lines.append(
            "- 混杂簇：{}；候选新类：{}".format(
                section["mixed_clusters"],
                section["new_category_candidates"],
            )
        )
        lines.append("")
        clusters = analysis.clusters if analysis is not None else []
        if clusters:
            lines.append("| 簇 | 规模 | 主标签 | 纯度 | 标记 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for info in clusters[:20]:
                lines.append(
                    "| {} | {} | {} | {:.1%} | {} |".format(
                        info.cluster_id,
                        info.size,
                        info.dominant_label,
                        info.purity,
                        _flag_text(info.flags),
                    )
                )
            if len(clusters) > 20:
                lines.append("")
                lines.append(
                    "（只列出前 20 个簇，共 {} 个簇）".format(
                        len(clusters)
                    )
                )
            lines.append("")
    lines.append("## 四、数据风险提示")
    lines.append("")
    warnings = summary_payload.get("warnings") or []
    if warnings:
        for index, warning in enumerate(warnings, 1):
            lines.append("{}. {}".format(index, warning))
    else:
        lines.append("未发现明显的数据风险。")
    lines.append("")
    lines.append("## 五、建议复核流程")
    lines.append("")
    lines.extend(
        [
            "1. 先打开 samples.csv，按 recommended_action 排序，"
            "从重复样本开始处理。",
            "2. 重复样本：对照 duplicates.csv 的成员与 min_sim / "
            "max_sim，确认后删除或合并标注。",
            "3. 疑似错标：在 issues.csv 里筛 issue_type=mislabel_suspect，"
            "结合 nearest_sample_id 复核标签。",
            "4. 混杂簇 / 候选新类：在 clusters.csv 里看 flags，"
            "确认是否需要拆簇或新增类别。",
            "5. 离群样本：参考 samples.csv 的 class_centroid_z 与 "
            "knn_label_agreement 判断是难例还是错标。",
            "6. 处理完数据后再跑一次本工具，观察健康分变化。",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _readme_text() -> str:
    """Build the README.txt content (column dictionary + workflow)."""

    lines = [
        "数据集聚类分析（DINOv2 数据体检）导出说明",
        "=" * 40,
        "",
        "本目录由 X-AnyLabeling 聚类分析功能生成，共 8 个文件：",
        "",
        "  report.json    完整机器可读结果（schema / analyses / summary）",
        "  samples.csv    逐样本明细（含最近邻、类别一致性与建议动作）",
        "  clusters.csv   逐簇明细",
        "  duplicates.csv 重复 / 近重复组明细",
        "  issues.csv     问题清单（每条带 1-3 的严重度）",
        "  summary.md     中文人读体检报告",
        "  params.json    本次运行的参数、模型快照与版本",
        "  README.txt     本说明",
        "",
        "编码：JSON / Markdown / TXT 为 UTF-8；CSV 为 UTF-8 BOM"
        "（utf-8-sig），可直接用 Excel 打开。",
        "",
        "samples.csv 列说明",
        "-" * 40,
        "sample_id            样本唯一 id（scope:图片相对路径#序号）",
        "scope                object=目标级裁剪样本，background=整图背景",
        "kind                 target / background",
        "image_relpath        图片相对路径",
        "image_abs_path       图片绝对路径",
        "label                标注类别",
        "shape_type           形状类型",
        "bbox_x0..bbox_y1     目标框（背景样本为 0）",
        "image_width/height   图片尺寸",
        "cluster_id           簇编号（按规模降序，0 最大）",
        "cluster_size         所属簇的样本数",
        "cluster_purity       所属簇的主标签纯度",
        "duplicate_group      重复组编号（空 = 不属于任何组）",
        "duplicate_group_size 重复组成员数",
        "nearest_sample_id    余弦最近邻样本 id",
        "nearest_sim          与最近邻的余弦相似度",
        "nearest_label        最近邻的标注类别",
        "class_centroid_dist  到本类质心的余弦距离",
        "class_centroid_z     该距离的稳健 z 分数（越大越离群）",
        "knn_label_agreement  k 近邻中同标签比例（空 = 邻居不足）",
        "knn_majority_label   k 近邻中的多数标签",
        "flags                命中标记，用分号分隔",
        "recommended_action   建议动作（优先级：重复 > 疑似错标 > "
        "混杂簇 > 离群 > 正常）",
        "low_res              1 = 低分辨率样本（低分辨率标记见配置）",
        "",
        "clusters.csv 列说明",
        "-" * 40,
        "cluster_id / size / dominant_label / purity / entropy",
        "mean_intra_cos          簇内平均余弦",
        "nearest_cluster_cos     到最近其他簇质心的平均余弦",
        "mean_centroid_dist      到本簇质心的平均余弦距离",
        "representatives         代表性样本 id（分号分隔）",
        "labels                  标签计数（JSON）",
        "flags                   mixed_labels / new_category_candidate",
        "",
        "duplicates.csv 列说明",
        "-" * 40,
        "kind      embedding=特征近重复，exact-file=同文件重复",
        "cross_class  1 = 组内标签不一致",
        "min_sim / max_sim  组成该组的相似度范围",
        "representative     组内平均相似度最高的样本 id",
        "members            成员样本 id（分号分隔）",
        "组已在分析阶段按图片合并：同一张图片的目标样本只会出现在同一组；",
        "size 为组内样本数，界面「图片数」按图片去重后统计。",
        "",
        "issues.csv 列说明",
        "-" * 40,
        "issue_type  duplicate / centroid_outlier / knn_disagree /",
        "            mislabel_suspect / mixed_cluster /",
        "            new_category_candidate",
        "severity    1=提示，2=需要复核，3=优先处理",
        "",
        "复核流程",
        "-" * 40,
        "1. 先看 summary.md 的健康分与风险提示，确定本轮重点。",
        "2. 打开 samples.csv，按 recommended_action 排序。",
        "3. 重复样本：用 duplicates.csv 的成员列表确认后删除或合并。",
        "4. 疑似错标：用 issues.csv（mislabel_suspect）与 nearest_* 列"
        "复核标签。",
        "5. 混杂簇 / 候选新类：看 clusters.csv 的 flags 与 labels 决定"
        "拆簇或新增类别。",
        "6. 处理后再跑一次，对比健康分与各比率的变化。",
        "",
        "注意：本工具只读不写数据集目录；导出目录与数据目录互相独立。",
    ]
    return "\n".join(lines) + "\n"


def export_result(
    result: ClusterResult, out_dir: str
) -> ExportSummary:
    """Export one run to a fresh report directory.

    Args:
        result: The completed cluster analysis result.
        out_dir: Requested export directory.  An existing non empty
            directory is never overwritten: a _2, _3, ... suffix is
            appended instead.

    Returns:
        The ExportSummary with the written directory, the file map and
        the row counters.

    Raises:
        ValueError: When out_dir is empty or lies inside the analyzed
            dataset directory.
    """

    dataset_dir = ""
    if result.dataset is not None:
        dataset_dir = str(result.dataset.dataset_dir or "")
    target = _prepare_out_dir(dataset_dir, out_dir)
    summary_payload = result.summary or summary_module.build_summary(result)
    samples, matrix = _all_samples(result)
    options = _run_options(result)
    scope_data = [
        _build_scope_data(result, scope, samples, matrix, options)
        for scope in (SCOPE_OBJECT, SCOPE_BACKGROUND)
    ]
    sample_rows = _sample_rows(scope_data)
    cluster_rows = _cluster_rows(scope_data)
    duplicate_rows = _duplicate_rows(scope_data)
    issue_rows = _issue_rows(scope_data)

    paths = {
        name: os.path.join(target, name) for name in REPORT_FILENAMES
    }
    _write_json(
        paths["report.json"],
        _report_document(result, summary_payload),
    )
    _write_csv(paths["samples.csv"], SAMPLE_COLUMNS, sample_rows)
    _write_csv(paths["clusters.csv"], CLUSTER_COLUMNS, cluster_rows)
    _write_csv(
        paths["duplicates.csv"], DUPLICATE_COLUMNS, duplicate_rows
    )
    _write_csv(paths["issues.csv"], ISSUE_COLUMNS, issue_rows)
    _write_text(
        paths["summary.md"],
        _summary_markdown(result, summary_payload),
    )
    _write_json(paths["params.json"], _params_document(result))
    _write_text(paths["README.txt"], _readme_text())
    return ExportSummary(
        out_dir=target,
        files=dict(paths),
        sample_rows=len(sample_rows),
        cluster_rows=len(cluster_rows),
        duplicate_groups=len(duplicate_rows),
        issue_rows=len(issue_rows),
    )
