"""Tests of the health summary and of the report exporter."""

import csv
import datetime
import json
import os

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import config, report, types
from anylabeling.custom.cluster_analysis.analysis import (
    clustering,
    duplicates,
    outliers,
    summary,
)

SUMMARY_KEYS = [
    "health_score",
    "breakdown",
    "object",
    "background",
    "dataset",
    "warnings",
]
BREAKDOWN_KEYS = [
    "dup_rate",
    "outlier_rate",
    "mislabel_rate",
    "purity_mean",
    "duplicate_penalty",
    "outlier_penalty",
    "mislabel_penalty",
    "impurity_penalty",
]
SECTION_KEYS = [
    "scope",
    "sample_count",
    "dup_groups",
    "dup_rate",
    "outlier_count",
    "mislabel_count",
    "mixed_clusters",
    "new_category_candidates",
    "cluster_count",
    "purity_mean",
]
DATASET_KEYS = [
    "images",
    "images_with_targets",
    "images_without_targets",
    "object_samples",
    "background_samples",
    "num_classes",
    "classes",
]
ACTIONS = {
    report.ACTION_DUPLICATE,
    report.ACTION_MISLABEL,
    report.ACTION_MIXED,
    report.ACTION_OUTLIER,
    report.ACTION_NORMAL,
}
ISSUE_TYPES = {
    "duplicate",
    "centroid_outlier",
    "knn_disagree",
    "mislabel_suspect",
    "mixed_cluster",
    "new_category_candidate",
}


def _sample(
    index,
    label,
    scope,
    relpath,
    shape_type="rectangle",
    bbox=(0.0, 0.0, 10.0, 10.0),
    width=64,
    height=48,
    low_res=False,
):
    kind = (
        types.KIND_TARGET
        if scope == types.SCOPE_OBJECT
        else types.KIND_BACKGROUND
    )
    return types.SampleSpec(
        sample_id=types.make_sample_id(scope, relpath, index),
        scope=scope,
        kind=kind,
        image_path="C:/data/" + relpath,
        image_relpath=relpath,
        label=label,
        shape_type=shape_type,
        shape_index=index if scope == types.SCOPE_OBJECT else -1,
        bbox=tuple(float(value) for value in bbox),
        width=int(width),
        height=int(height),
        low_res=bool(low_res),
    )


def _analysis(
    scope, samples, matrix, options, image_sha1_by_relpath=None
):
    found = duplicates.find_duplicates(
        samples, matrix, options, image_sha1_by_relpath
    )
    hits = outliers.find_outliers(samples, matrix, options)
    infos, cluster_of, scatter, metrics, warnings = (
        clustering.run_clustering(
            samples,
            matrix,
            matrix,
            options,
            np.random.default_rng(options.seed),
        )
    )
    return types.AnalysisResult(
        scope=scope,
        duplicates=found,
        outliers=hits,
        clusters=infos,
        cluster_of=cluster_of,
        metrics=metrics,
        warnings=warnings,
        scatter_xy=scatter,
    )


def _build_result(ca_work, ca_fakes, unicode_names=False):
    root = os.path.join(ca_work, "dataset")
    os.makedirs(root, exist_ok=True)
    object_matrix, object_index = ca_fakes.make_embeddings(
        n_per_cluster=8, n_clusters=3, dim=12, seed=7
    )
    background_matrix, background_index = ca_fakes.make_embeddings(
        n_per_cluster=3, n_clusters=2, dim=12, seed=99
    )
    names = ("行人", "车辆", "路牌") if unicode_names else (
        "person",
        "car",
        "sign",
    )
    object_labels = [names[int(item)] for item in object_index]
    object_labels[0] = names[1]
    scene_names = ("场景A", "场景B") if unicode_names else (
        "scene_a",
        "scene_b",
    )
    background_labels = [
        scene_names[int(item)] for item in background_index
    ]
    object_samples = []
    for index, label in enumerate(object_labels):
        if unicode_names:
            relpath = "目标/图_{:03d}.jpg".format(index)
        else:
            relpath = "objects/img_{:03d}.jpg".format(index)
        object_samples.append(
            _sample(index, label, types.SCOPE_OBJECT, relpath)
        )
    background_samples = []
    for index, label in enumerate(background_labels):
        if unicode_names:
            relpath = "背景/整图_{:03d}.jpg".format(index)
        else:
            relpath = "bg/img_{:03d}.jpg".format(index)
        background_samples.append(
            _sample(index, label, types.SCOPE_BACKGROUND, relpath)
        )
    matrix = np.concatenate(
        [object_matrix, background_matrix], axis=0
    )
    samples = object_samples + background_samples
    embeddings = types.EmbeddingSet(samples=samples, matrix=matrix)
    options = config.AnalysisOptions(
        dup_threshold=0.95,
        knn_k=5,
        min_class_samples=5,
        purity_threshold=0.7,
        min_cluster_size=2,
        seed=42,
    )
    object_analysis = _analysis(
        types.SCOPE_OBJECT, object_samples, object_matrix, options
    )
    background_analysis = _analysis(
        types.SCOPE_BACKGROUND,
        background_samples,
        background_matrix,
        options,
    )
    classes = {
        name: object_labels.count(name) for name in names
    }
    dataset = types.DatasetIndex(
        dataset_dir=root,
        records=[],
        samples=samples,
        classes=classes,
        stats=types.ScanStats(
            images=10,
            labeled_images=10,
            images_with_targets=6,
            images_without_targets=4,
            object_samples=len(object_samples),
            background_samples=len(background_samples),
        ),
        warnings=["扫描阶段示例警告"],
    )
    model = types.ModelInfo(
        variant="dinov2-small",
        display_name="DINOv2 ViT-S/14",
        onnx_path=os.path.join(ca_work, "model.onnx"),
        sha256="a" * 64,
        dim=384,
        device="cpu",
        input_size=224,
    )
    run_config = config.ClusterConfig(
        dataset=config.DatasetOptions(dataset_dir=root),
        model=config.ModelOptions(),
        analysis=options,
    )
    timings = types.RunTimings(
        scan_s=0.5,
        model_s=0.1,
        extract_s=1.2,
        analyze_s=0.8,
        total_s=2.6,
        cache_hits=3,
        cache_misses=27,
        samples=len(samples),
        ms_per_sample=40.0,
    )
    result = types.ClusterResult(
        config=run_config,
        model=model,
        dataset=dataset,
        embeddings=embeddings,
        object_analysis=object_analysis,
        background_analysis=background_analysis,
        summary={},
        warnings=[],
        timings=timings,
    )
    result.summary = summary.build_summary(result)
    return result, root


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_text(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _export(ca_work, result, name="out"):
    return report.export_result(result, os.path.join(ca_work, name))


def test_summary_schema_matches_the_frozen_contract(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    payload = result.summary
    assert list(payload) == SUMMARY_KEYS
    assert list(payload["breakdown"]) == BREAKDOWN_KEYS
    assert list(payload["object"]) == SECTION_KEYS
    assert list(payload["background"]) == SECTION_KEYS
    assert list(payload["dataset"]) == DATASET_KEYS
    assert payload["object"]["scope"] == types.SCOPE_OBJECT
    assert payload["background"]["scope"] == types.SCOPE_BACKGROUND
    assert payload["object"]["sample_count"] == 24
    assert payload["background"]["sample_count"] == 6
    assert payload["object"]["cluster_count"] == 3
    assert payload["dataset"]["num_classes"] == 3
    assert payload["dataset"]["object_samples"] == 24
    assert payload["dataset"]["background_samples"] == 6
    assert isinstance(payload["warnings"], list)
    breakdown = payload["breakdown"]
    penalties = sum(
        breakdown[key]
        for key in (
            "duplicate_penalty",
            "outlier_penalty",
            "mislabel_penalty",
            "impurity_penalty",
        )
    )
    assert payload["health_score"] == pytest.approx(
        100.0 - penalties, abs=0.05
    )
    assert 0.0 <= payload["health_score"] <= 100.0
    assert 0.0 <= breakdown["purity_mean"] <= 1.0
    assert 0.0 <= breakdown["dup_rate"] <= 1.0


def test_summary_counts_duplicate_and_mislabel(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    payload = result.summary
    assert payload["breakdown"]["dup_rate"] > 0.3
    mislabel = [
        hit
        for hit in result.object_analysis.outliers
        if "mislabel_suspect" in hit.flags
    ]
    assert mislabel
    assert payload["object"]["mislabel_count"] == len(mislabel)
    assert any("重复" in item for item in payload["warnings"])


def test_empty_result_scores_full_health():
    payload = summary.build_summary(types.ClusterResult())
    assert payload["health_score"] == 100.0
    assert payload["breakdown"]["purity_mean"] == 1.0
    assert payload["dataset"]["num_classes"] == 0
    assert payload["warnings"] == []


def test_summary_warning_rules():
    analysis = types.AnalysisResult(scope=types.SCOPE_OBJECT)
    analysis.cluster_of = {
        "object:img.jpg#{}".format(index): 0 for index in range(100)
    }
    member_ids = tuple(
        "object:img.jpg#{}".format(index) for index in range(40)
    )
    analysis.duplicates = [
        types.DuplicateGroup(
            group_id=0,
            scope=types.SCOPE_OBJECT,
            kind="embedding",
            members=member_ids,
            min_sim=0.96,
            max_sim=1.0,
            labels={"a": 40},
            cross_class=False,
            representative=member_ids[0],
        )
    ]
    analysis.outliers = [
        types.OutlierHit(
            sample_id="object:img.jpg#{}".format(index),
            label="a",
            centroid_dist=0.9,
            robust_z=6.0,
            knn_agreement=0.2,
            knn_majority_label="b",
            flags=("centroid_outlier", "knn_disagree", "mislabel_suspect"),
            priority=0.9,
        )
        for index in range(6)
    ]
    analysis.clusters = [
        types.ClusterInfo(
            cluster_id=0,
            scope=types.SCOPE_OBJECT,
            size=10,
            label_distribution={"a": 5, "b": 5},
            purity=0.5,
            entropy=1.0,
            dominant_label="a",
            mean_intra_cos=0.9,
            nearest_cluster_cos=0.1,
            flags=("mixed_labels",),
        ),
        types.ClusterInfo(
            cluster_id=1,
            scope=types.SCOPE_OBJECT,
            size=90,
            label_distribution={"a": 90},
            purity=1.0,
            entropy=0.0,
            dominant_label="a",
            mean_intra_cos=0.9,
            nearest_cluster_cos=0.1,
            flags=(),
        ),
    ]
    dataset = types.DatasetIndex(
        dataset_dir="C:/data",
        classes={"a": 100, "b": 2, "c": 2},
        stats=types.ScanStats(
            images=10,
            labeled_images=10,
            images_with_targets=4,
            images_without_targets=6,
            object_samples=100,
            background_samples=0,
        ),
    )
    result = types.ClusterResult(
        config=config.ClusterConfig(),
        dataset=dataset,
        object_analysis=analysis,
    )
    payload = summary.build_summary(result)
    warnings = payload["warnings"]
    assert len(warnings) == 5
    joined = "\n".join(warnings)
    assert "类别不均衡" in joined
    assert "无目标图" in joined
    assert "重复" in joined
    assert "疑似错标" in joined
    assert "低纯度簇" in joined
    assert payload["breakdown"]["dup_rate"] == pytest.approx(0.4)
    assert payload["breakdown"]["mislabel_rate"] == pytest.approx(0.06)
    assert payload["breakdown"]["purity_mean"] == pytest.approx(0.95)
    expected = 100.0 - 30.0 * 0.4 - 25.0 * 0.06 - 25.0 * 0.06
    expected -= 20.0 * (1.0 - 0.95)
    assert payload["health_score"] == pytest.approx(expected, abs=0.05)


def test_summary_without_dataset_uses_embeddings(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    result.dataset = None
    payload = summary.build_summary(result)
    assert payload["dataset"]["object_samples"] == 24
    assert payload["dataset"]["background_samples"] == 6
    assert payload["dataset"]["num_classes"] == 3
    assert payload["dataset"]["images"] == 30


def test_export_creates_the_eight_files(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    assert os.path.isdir(exported.out_dir)
    assert sorted(exported.files) == sorted(report.REPORT_FILENAMES)
    assert sorted(os.listdir(exported.out_dir)) == sorted(
        report.REPORT_FILENAMES
    )
    assert len(report.REPORT_FILENAMES) == 8
    for path in exported.files.values():
        assert os.path.isfile(path)
    assert exported.sample_rows == 30
    assert exported.cluster_rows == 5
    assert exported.duplicate_groups == (
        len(result.object_analysis.duplicates)
        + len(result.background_analysis.duplicates)
    )
    assert exported.issue_rows > 0


def test_csv_files_have_fixed_headers_and_bom(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    expectations = (
        ("samples.csv", report.SAMPLE_COLUMNS, exported.sample_rows),
        ("clusters.csv", report.CLUSTER_COLUMNS, exported.cluster_rows),
        (
            "duplicates.csv",
            report.DUPLICATE_COLUMNS,
            exported.duplicate_groups,
        ),
        ("issues.csv", report.ISSUE_COLUMNS, exported.issue_rows),
    )
    for name, columns, expected_rows in expectations:
        path = exported.files[name]
        with open(path, "rb") as handle:
            assert handle.read(3) == b"\xef\xbb\xbf"
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        assert reader.fieldnames == list(columns)
        assert len(rows) == expected_rows
        assert all(set(row) == set(columns) for row in rows)


def test_samples_csv_content(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    rows = _read_csv(exported.files["samples.csv"])
    assert len(rows) == 30
    assert all(row["recommended_action"] in ACTIONS for row in rows)
    duplicate_rows = [row for row in rows if row["duplicate_group"]]
    assert duplicate_rows
    for row in duplicate_rows:
        assert "duplicate" in row["flags"].split(";")
        assert int(row["duplicate_group_size"]) >= 2
        assert row["recommended_action"] == report.ACTION_DUPLICATE
    mislabel_rows = [
        row for row in rows if "mislabel_suspect" in row["flags"]
    ]
    assert mislabel_rows
    # 重复的优先级高于疑似错标：示例里该样本同时属于重复组
    assert mislabel_rows[0]["recommended_action"] == (
        report.ACTION_DUPLICATE
    )
    for row in rows:
        assert row["cluster_id"] != ""
        assert float(row["cluster_purity"]) > 0.0
        assert int(row["cluster_size"]) >= 1
        assert 0.0 <= float(row["nearest_sim"]) <= 1.0001
        assert row["nearest_sample_id"] != row["sample_id"]
        assert 0.0 <= float(row["knn_label_agreement"]) <= 1.0
        assert row["knn_majority_label"] != ""
        assert row["low_res"] == "0"
        assert float(row["bbox_x0"]) < float(row["bbox_x1"])
    object_rows = [
        row for row in rows if row["scope"] == types.SCOPE_OBJECT
    ]
    assert all(row["class_centroid_z"] != "" for row in object_rows)
    assert all(
        float(row["class_centroid_dist"]) >= 0.0 for row in object_rows
    )
    background_rows = [
        row for row in rows if row["scope"] == types.SCOPE_BACKGROUND
    ]
    assert background_rows
    assert all(row["kind"] == types.KIND_BACKGROUND for row in background_rows)
    assert all(
        row["class_centroid_z"] == "" for row in background_rows
    )


def test_recommended_action_priority():
    action = report._recommended_action
    assert action(["duplicate", "mislabel_suspect"]) == (
        report.ACTION_DUPLICATE
    )
    assert action(["mislabel_suspect", "mixed_labels"]) == (
        report.ACTION_MISLABEL
    )
    assert action(["mixed_labels", "centroid_outlier"]) == (
        report.ACTION_MIXED
    )
    assert action(["centroid_outlier", "outlier_top_pct"]) == (
        report.ACTION_OUTLIER
    )
    assert action([]) == report.ACTION_NORMAL


def test_clusters_and_duplicates_csv_content(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    cluster_rows = _read_csv(exported.files["clusters.csv"])
    assert len(cluster_rows) == 5
    for row in cluster_rows:
        assert 0.0 <= float(row["purity"]) <= 1.0
        assert int(row["size"]) >= 1
        assert isinstance(json.loads(row["labels"]), dict)
        assert row["representatives"]
    duplicate_rows = _read_csv(exported.files["duplicates.csv"])
    assert duplicate_rows
    for row in duplicate_rows:
        assert row["kind"] in ("embedding", "exact-file")
        members = row["members"].split(";")
        assert len(members) == int(row["size"])
        assert float(row["min_sim"]) <= float(row["max_sim"])
        assert row["representative"] in members


def test_issues_csv_content(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    rows = _read_csv(exported.files["issues.csv"])
    assert rows
    for row in rows:
        assert row["issue_type"] in ISSUE_TYPES
        assert int(row["severity"]) in (1, 2, 3)
        assert row["message"]
        assert row["recommended_action"] in ACTIONS
    seen = {row["issue_type"] for row in rows}
    assert "duplicate" in seen
    assert "mislabel_suspect" in seen


def test_report_json_schema(ca_work, ca_fakes):
    result, dataset_root = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    document = _read_json(exported.files["report.json"])
    assert document["schema_version"] == config.REPORT_SCHEMA_VERSION
    parsed = datetime.datetime.fromisoformat(document["generated_at"])
    assert parsed.tzinfo is not None
    from anylabeling.app_info import __version__

    assert document["app_version"] == __version__
    assert document["feature_version"] == config.FEATURE_VERSION
    assert document["config"]["feature_version"] == config.FEATURE_VERSION
    assert document["model"]["variant"] == "dinov2-small"
    assert document["model"]["dim"] == 384
    assert document["dataset"]["dataset_dir"] == dataset_root
    assert document["dataset"]["stats"]["images"] == 10
    assert document["dataset"]["classes"]["person"] == 7
    assert set(document["analyses"]) == {"object", "background"}
    for scope in ("object", "background"):
        section = document["analyses"][scope]
        assert set(section) == {
            "metrics",
            "clusters",
            "duplicates",
            "outliers",
            "new_category_candidates",
        }
        assert isinstance(section["clusters"], list)
        assert "scatter" not in json.dumps(section)
    assert document["analyses"]["object"]["metrics"]["k"] == 3
    assert document["summary"]["health_score"] == (
        result.summary["health_score"]
    )
    assert set(document["timings"]) == {
        "scan_s",
        "model_s",
        "extract_s",
        "analyze_s",
        "total_s",
        "cache_hits",
        "cache_misses",
        "samples",
        "ms_per_sample",
    }


def test_report_computes_missing_summary(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    result.summary = {}
    exported = _export(ca_work, result, "no_summary")
    document = _read_json(exported.files["report.json"])
    assert document["summary"]["health_score"] == pytest.approx(
        summary.build_summary(result)["health_score"]
    )


def test_params_and_readme(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    params = _read_json(exported.files["params.json"])
    assert set(params) == {"config", "model", "versions"}
    assert params["versions"]["report_schema_version"] == (
        config.REPORT_SCHEMA_VERSION
    )
    assert params["config"]["analysis"]["dup_threshold"] == pytest.approx(
        result.config.analysis.dup_threshold
    )
    readme = _read_text(exported.files["README.txt"])
    assert "samples.csv" in readme
    assert "recommended_action" in readme
    assert "复核流程" in readme


def test_summary_markdown_is_readable(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    exported = _export(ca_work, result)
    text = _read_text(exported.files["summary.md"])
    assert "# 数据集体检报告" in text
    assert "目标级" in text
    assert "背景整图级" in text
    assert "健康分" in text
    assert "数据风险提示" in text
    assert "建议复核流程" in text
    assert "person" in text


def test_unicode_labels_and_paths_roundtrip(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes, unicode_names=True)
    exported = _export(ca_work, result, "unicode")
    markdown = _read_text(exported.files["summary.md"])
    assert "行人" in markdown
    rows = _read_csv(exported.files["samples.csv"])
    assert any("行人" in row["label"] for row in rows)
    assert any("目标/" in row["image_relpath"] for row in rows)
    document = _read_json(exported.files["report.json"])
    labels = {
        cluster["dominant_label"]
        for cluster in document["analyses"]["object"]["clusters"]
    }
    assert "行人" in labels
    duplicate_text = _read_text(exported.files["duplicates.csv"])
    assert "行人" in duplicate_text


def test_directory_collision_never_overwrites(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    first = _export(ca_work, result)
    original = {
        name: os.path.getsize(path)
        for name, path in first.files.items()
    }
    original_json = _read_text(first.files["report.json"])
    second = report.export_result(result, first.out_dir)
    assert second.out_dir == first.out_dir + "_2"
    assert os.path.isfile(second.files["report.json"])
    assert {
        name: os.path.getsize(path)
        for name, path in first.files.items()
    } == original
    assert _read_text(first.files["report.json"]) == original_json
    third = report.export_result(result, first.out_dir)
    assert third.out_dir == first.out_dir + "_3"


def test_existing_empty_directory_is_reused(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    empty = os.path.join(ca_work, "empty_target")
    os.makedirs(empty)
    exported = report.export_result(result, empty)
    assert exported.out_dir == os.path.abspath(empty)
    assert os.path.isfile(os.path.join(empty, "report.json"))


def test_existing_non_empty_directory_is_suffixed(ca_work, ca_fakes):
    result, _ = _build_result(ca_work, ca_fakes)
    occupied = os.path.join(ca_work, "occupied")
    os.makedirs(occupied)
    marker = os.path.join(occupied, "user_file.txt")
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write("请保留我")
    exported = report.export_result(result, occupied)
    assert exported.out_dir == occupied + "_2"
    with open(marker, encoding="utf-8") as handle:
        assert handle.read() == "请保留我"


def test_export_inside_dataset_directory_is_refused(ca_work, ca_fakes):
    result, dataset_root = _build_result(ca_work, ca_fakes)
    inside = os.path.join(dataset_root, "report")
    with pytest.raises(ValueError) as error:
        report.export_result(result, inside)
    assert "数据目录" in str(error.value)
    assert not os.path.exists(inside)
    with pytest.raises(ValueError):
        report.export_result(result, dataset_root)
    assert not os.path.exists(os.path.join(dataset_root, "report.json"))


def test_export_empty_result(ca_work):
    empty = types.ClusterResult(
        config=config.ClusterConfig(),
        model=None,
        dataset=None,
        embeddings=None,
        object_analysis=None,
        background_analysis=None,
        summary={},
        timings=types.RunTimings(),
    )
    exported = report.export_result(
        empty, os.path.join(ca_work, "empty_run")
    )
    assert exported.sample_rows == 0
    assert exported.cluster_rows == 0
    assert exported.duplicate_groups == 0
    assert exported.issue_rows == 0
    assert sorted(os.listdir(exported.out_dir)) == sorted(
        report.REPORT_FILENAMES
    )
    document = _read_json(exported.files["report.json"])
    assert document["model"] == {}
    assert document["dataset"]["stats"] == {}
    assert document["summary"]["health_score"] == 100.0
    rows = _read_csv(exported.files["samples.csv"])
    assert rows == []
