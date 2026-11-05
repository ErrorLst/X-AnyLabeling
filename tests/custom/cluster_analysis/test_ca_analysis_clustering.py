"""Tests of the clustering stage."""

from collections import Counter

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import types
from anylabeling.custom.cluster_analysis.analysis import clustering
from anylabeling.custom.cluster_analysis.config import AnalysisOptions


def _sample(index, label, scope=types.SCOPE_OBJECT):
    relpath = "img_{:03d}.jpg".format(index)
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
        bbox=(0.0, 0.0, 10.0, 10.0),
    )


def _options(**kwargs):
    return AnalysisOptions(**kwargs)


def _unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _samples(labels, scope=types.SCOPE_OBJECT):
    return [_sample(index, label, scope) for index, label in enumerate(labels)]


def _purity(labels, truth):
    total = 0
    for cluster in sorted(set(labels.tolist())):
        members = [
            truth[index]
            for index, value in enumerate(labels.tolist())
            if value == cluster
        ]
        total += max(Counter(members).values())
    return total / float(len(truth))


def _blobs(ca_fakes, per_cluster=30, clusters=3, dim=16):
    matrix, index_labels = ca_fakes.make_embeddings(
        n_per_cluster=per_cluster, n_clusters=clusters, dim=dim
    )
    labels = ["cls{}".format(item) for item in index_labels]
    return matrix, labels


def _two_blobs(seed=5, first_labels=None, second_labels=None):
    rng = np.random.default_rng(seed)
    first = _unit(rng.standard_normal((1, 12)))[0]
    second = _unit(rng.standard_normal((1, 12)))[0]
    first_labels = first_labels or ["person"] * 10
    second_labels = second_labels or ["bike"] * 10
    rows = []
    labels = []
    for item in first_labels:
        rows.append(first + rng.standard_normal(12) * 0.03)
        labels.append(item)
    for item in second_labels:
        rows.append(second + rng.standard_normal(12) * 0.03)
        labels.append(item)
    matrix = _unit(rows).astype(np.float32)
    return matrix, labels


def test_kmeans_recovers_separated_blobs(ca_fakes):
    matrix, labels = _blobs(ca_fakes)
    predicted, centroids, inertia = clustering.kmeans(matrix, 3)
    assert predicted.shape == (len(labels),)
    assert predicted.dtype == np.int32
    assert centroids.shape == (3, matrix.shape[1])
    assert inertia >= 0.0
    assert _purity(predicted, labels) > 0.95


def test_kmeans_is_deterministic(ca_fakes):
    matrix, _ = _blobs(ca_fakes)
    first = clustering.kmeans(matrix, 3, seed=9)
    second = clustering.kmeans(matrix, 3, seed=9)
    assert np.array_equal(first[0], second[0])
    assert np.allclose(first[1], second[1])
    assert first[2] == pytest.approx(second[2])


def test_kmeans_single_cluster_and_k_above_n():
    matrix = _unit(np.random.default_rng(2).standard_normal((6, 5)))
    labels, centroids, inertia = clustering.kmeans(matrix, 1)
    assert set(labels.tolist()) == {0}
    assert centroids.shape == (1, 5)
    assert inertia > 0.0
    labels, centroids, inertia = clustering.kmeans(matrix, 20)
    assert labels.tolist() == list(range(6))
    assert centroids.shape == (6, 5)
    assert inertia == 0.0


def test_kmeans_empty_input_and_duplicates():
    labels, centroids, inertia = clustering.kmeans(
        np.zeros((0, 4), np.float32), 3
    )
    assert labels.shape == (0,)
    assert centroids.shape == (0, 4)
    assert inertia == 0.0
    duplicated = np.asarray(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], np.float32
    )
    labels, centroids, inertia = clustering.kmeans(duplicated, 3)
    assert np.all(np.isfinite(centroids))
    assert np.all(np.isfinite(inertia))
    assert set(labels.tolist()).issubset({0, 1, 2})


def test_auto_k_finds_three_blobs(ca_fakes):
    matrix, _ = _blobs(ca_fakes)
    options = _options()
    rng = np.random.default_rng(options.seed)
    best, scores = clustering.auto_k(matrix, options, rng)
    assert best == 3
    assert sorted(scores) == [2, 3, 4, 5, 6]
    assert scores[3] == max(scores.values())


def test_auto_k_small_input():
    options = _options()
    rng = np.random.default_rng(0)
    matrix = _unit(np.random.default_rng(1).standard_normal((2, 4)))
    assert clustering.auto_k(matrix, options, rng) == (1, {})
    assert clustering.auto_k(
        np.zeros((0, 4), np.float32), options, rng
    ) == (1, {})


def test_auto_k_reports_progress(ca_fakes):
    matrix, _ = _blobs(ca_fakes)
    recorder = ca_fakes.ProgressRecorder()
    best, _ = clustering.auto_k(
        matrix,
        _options(),
        np.random.default_rng(0),
        progress=recorder,
    )
    assert best == 3
    assert recorder.stages()
    assert all(stage == "analyze" for stage in recorder.stages())


def test_run_clustering_three_blobs(ca_fakes):
    matrix, labels = _blobs(ca_fakes)
    samples = _samples(labels)
    options = _options()
    infos, cluster_of, scatter, metrics, warnings = (
        clustering.run_clustering(
            samples,
            matrix,
            matrix,
            options,
            np.random.default_rng(options.seed),
        )
    )
    assert warnings == []
    assert len(infos) == 3
    assert metrics["k"] == 3
    assert metrics["clusters"] == 3
    assert metrics["noise_ratio"] == 0.0
    assert metrics["purity_mean"] > 0.95
    assert metrics["purity_weighted"] > 0.95
    assert metrics["silhouette"] > 0.7
    assert sum(info.size for info in infos) == len(samples)
    assert [info.size for info in infos] == sorted(
        [info.size for info in infos], reverse=True
    )
    assert len(cluster_of) == len(samples)
    assert set(cluster_of) == {sample.sample_id for sample in samples}
    assert scatter.shape == (len(samples), 2)
    assert np.all(np.isfinite(scatter))
    for info in infos:
        assert info.purity > 0.95
        assert info.flags == ()
        assert info.scope == types.SCOPE_OBJECT
        assert 1 <= len(info.representatives) <= 3
        assert info.mean_intra_cos > 0.8
        assert info.nearest_cluster_cos < 0.5
        assert info.mean_centroid_dist >= 0.0


def test_run_clustering_auto_matches_manual(ca_fakes):
    matrix, labels = _blobs(ca_fakes)
    samples = _samples(labels)
    rng = np.random.default_rng(7)
    auto = clustering.run_clustering(
        samples, matrix, matrix, _options(), rng
    )
    manual = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        _options(cluster_algo="kmeans-manual", cluster_k=3),
        np.random.default_rng(7),
    )
    assert auto[3]["k"] == 3
    assert manual[3]["k"] == 3
    assert auto[3]["k"] == manual[3]["k"]


def test_manual_zero_falls_back_to_auto(ca_fakes):
    matrix, labels = _blobs(ca_fakes)
    samples = _samples(labels)
    options = _options(cluster_algo="kmeans-manual", cluster_k=0)
    infos, _, _, metrics, warnings = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        options,
        np.random.default_rng(3),
    )
    assert metrics["k"] == 3
    assert any("自动" in item for item in warnings)
    assert len(infos) == 3


def test_manual_k_above_samples_is_clamped():
    matrix = _unit(np.random.default_rng(8).standard_normal((5, 6)))
    samples = _samples(["a", "b", "a", "b", "a"])
    options = _options(cluster_algo="kmeans-manual", cluster_k=20)
    infos, _, _, metrics, warnings = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        options,
        np.random.default_rng(0),
    )
    assert metrics["k"] == 5
    assert all(info.size == 1 for info in infos)
    assert any("超过样本数" in item for item in warnings)


def test_agglomerative_small_scope(ca_fakes):
    matrix, labels = _blobs(ca_fakes)
    samples = _samples(labels)
    options = _options(cluster_algo="agglomerative")
    infos, _, _, metrics, warnings = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        options,
        np.random.default_rng(0),
    )
    assert warnings == []
    assert metrics["k"] == 3
    assert len(infos) == 3
    assert metrics["purity_weighted"] > 0.95


def test_agglomerative_falls_back_above_limit():
    rng = np.random.default_rng(11)
    count = 5001
    matrix = rng.standard_normal((count, 8)).astype(np.float32)
    samples = _samples(["cls{}".format(i % 5) for i in range(count)])
    options = _options(cluster_algo="agglomerative", cluster_k=4)
    infos, cluster_of, scatter, metrics, warnings = (
        clustering.run_clustering(
            samples,
            matrix,
            matrix,
            options,
            np.random.default_rng(0),
        )
    )
    assert any("回退" in item for item in warnings)
    assert metrics["k"] >= 2
    assert len(infos) == metrics["k"]
    assert len(cluster_of) == count
    assert scatter.shape == (count, 2)


def test_mixed_cluster_flag():
    matrix, labels = _two_blobs(
        first_labels=["person"] * 5 + ["car"] * 5
    )
    samples = _samples(labels)
    options = _options(
        cluster_algo="kmeans-manual",
        cluster_k=2,
        purity_threshold=0.7,
        min_cluster_size=5,
    )
    infos, _, _, _, _ = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        options,
        np.random.default_rng(0),
    )
    mixed = [info for info in infos if "mixed_labels" in info.flags]
    assert len(mixed) == 1
    assert mixed[0].purity == pytest.approx(0.5, abs=1e-6)
    assert mixed[0].size == 10
    assert "new_category_candidate" not in mixed[0].flags
    clean = [info for info in infos if info is not mixed[0]][0]
    assert clean.flags == ()
    assert clean.purity == pytest.approx(1.0)


def test_new_category_candidate_by_dominant_share():
    matrix, labels = _two_blobs(
        first_labels=["a", "b", "c", "d"] * 3,
        second_labels=["bike"] * 12,
    )
    samples = _samples(labels)
    options = _options(
        cluster_algo="kmeans-manual",
        cluster_k=2,
        purity_threshold=0.7,
        min_cluster_size=5,
    )
    infos, _, _, _, _ = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        options,
        np.random.default_rng(0),
    )
    flagged = [
        info
        for info in infos
        if "new_category_candidate" in info.flags
    ]
    assert len(flagged) == 1
    assert flagged[0].purity == pytest.approx(0.25)
    assert "mixed_labels" in flagged[0].flags


def test_new_category_candidate_far_from_known_classes():
    rng = np.random.default_rng(21)
    first = _unit(rng.standard_normal((1, 12)))[0]
    second = _unit(rng.standard_normal((1, 12)))[0]
    rows = []
    labels = []
    for _ in range(50):
        rows.append(first + rng.standard_normal(12) * 0.03)
        labels.append("person")
    for _ in range(8):
        rows.append(second + rng.standard_normal(12) * 0.03)
        labels.append("person")
    matrix = _unit(rows).astype(np.float32)
    samples = _samples(labels)
    options = _options(
        cluster_algo="kmeans-manual",
        cluster_k=2,
        purity_threshold=0.7,
        min_cluster_size=5,
    )
    infos, _, _, _, _ = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        options,
        np.random.default_rng(0),
    )
    flagged = [
        info
        for info in infos
        if "new_category_candidate" in info.flags
    ]
    assert len(flagged) == 1
    assert flagged[0].size == 8
    assert "mixed_labels" not in flagged[0].flags


def test_run_clustering_empty_scope():
    options = _options()
    empty = np.zeros((0, 6), np.float32)
    infos, cluster_of, scatter, metrics, warnings = (
        clustering.run_clustering(
            [], empty, empty, options, np.random.default_rng(0)
        )
    )
    assert infos == []
    assert cluster_of == {}
    assert scatter.shape == (0, 2)
    assert metrics["k"] == 0
    assert metrics["clusters"] == 0
    assert metrics["purity_mean"] == 1.0
    assert warnings


def test_run_clustering_single_sample():
    matrix = np.ones((1, 6), np.float32)
    samples = [_sample(0, "person")]
    options = _options()
    infos, cluster_of, scatter, metrics, warnings = (
        clustering.run_clustering(
            samples, matrix, matrix, options, np.random.default_rng(0)
        )
    )
    assert len(infos) == 1
    info = infos[0]
    assert info.cluster_id == 0
    assert info.size == 1
    assert info.purity == 1.0
    assert info.entropy == 0.0
    assert info.dominant_label == "person"
    assert info.representatives == (samples[0].sample_id,)
    assert cluster_of == {samples[0].sample_id: 0}
    assert scatter.shape == (1, 2)
    assert metrics["k"] == 1
    assert warnings


def test_two_samples_form_one_cluster():
    matrix = _unit(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], np.float32)
    )
    samples = _samples(["person", "car"])
    infos, cluster_of, scatter, metrics, warnings = (
        clustering.run_clustering(
            samples,
            matrix,
            matrix,
            _options(),
            np.random.default_rng(0),
        )
    )
    assert len(infos) == 1
    assert infos[0].size == 2
    assert metrics["k"] == 1
    assert scatter.shape == (2, 2)
    assert warnings


def test_background_scope_is_preserved(ca_fakes):
    matrix, labels = _blobs(ca_fakes)
    samples = _samples(labels, scope=types.SCOPE_BACKGROUND)
    infos, _, _, _, _ = clustering.run_clustering(
        samples,
        matrix,
        matrix,
        _options(cluster_algo="kmeans-manual", cluster_k=3),
        np.random.default_rng(0),
    )
    assert all(info.scope == types.SCOPE_BACKGROUND for info in infos)
