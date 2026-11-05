"""Tests of the pure vector helpers (analysis.vectors)."""

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis.analysis import vectors


def _unit(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_l2_normalize_rows_have_unit_norm():
    rng = np.random.default_rng(3)
    matrix = rng.standard_normal((25, 7)).astype(np.float32) * 5.0
    out = vectors.l2_normalize(matrix)
    assert out.shape == matrix.shape
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_l2_normalize_protects_zero_rows():
    matrix = np.zeros((3, 4), np.float32)
    matrix[0] = [3.0, 4.0, 0.0, 0.0]
    out = vectors.l2_normalize(matrix)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[1:], 0.0)
    assert np.allclose(out[0], [0.6, 0.8, 0.0, 0.0], atol=1e-6)


def test_l2_normalize_other_axis():
    matrix = np.array([[3.0, 4.0], [0.0, 2.0]], np.float32)
    out = vectors.l2_normalize(matrix, axis=0)
    assert np.allclose(np.linalg.norm(out, axis=0), 1.0)


def test_cosine_knn_matches_bruteforce():
    rng = np.random.default_rng(11)
    matrix = _unit(rng.standard_normal((70, 12)))
    k = 5
    indices, sims = vectors.cosine_knn(matrix, k)
    assert indices.shape == (70, k)
    assert indices.dtype == np.int32
    assert sims.dtype == np.float32
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    for row in range(70):
        expected = np.argsort(-similarity[row], kind="stable")[:k]
        assert np.array_equal(indices[row], expected)
        assert np.allclose(sims[row], similarity[row, expected], atol=1e-6)
        assert row not in set(indices[row].tolist())


def test_cosine_knn_is_deterministic_and_handles_ties():
    matrix = np.zeros((5, 4), np.float32)
    matrix[0] = [1, 0, 0, 0]
    matrix[1] = [1, 0, 0, 0]
    matrix[2] = [0, 1, 0, 0]
    first = vectors.cosine_knn(matrix, 2)
    second = vectors.cosine_knn(matrix, 2)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[0][0].tolist() == [1, 2]


def test_cosine_knn_clamps_k_and_edges():
    matrix = _unit(np.random.default_rng(1).standard_normal((3, 4)))
    indices, sims = vectors.cosine_knn(matrix, 10)
    assert indices.shape == (3, 2)
    assert sims.shape == (3, 2)
    assert vectors.cosine_knn(np.zeros((1, 4), np.float32), 3)[0].shape == (
        1,
        0,
    )
    assert vectors.cosine_knn(np.zeros((0, 4), np.float32), 3)[0].shape == (
        0,
        0,
    )
    indices, _ = vectors.cosine_knn(matrix, 3, exclude_self=False)
    assert indices.shape == (3, 3)
    assert all(row in indices[row].tolist() for row in range(3))


def test_cosine_knn_small_chunk_matches_default():
    rng = np.random.default_rng(21)
    matrix = _unit(rng.standard_normal((33, 6)))
    expected = vectors.cosine_knn(matrix, 4)
    chunked = vectors.cosine_knn(matrix, 4, chunk_size=5)
    assert np.array_equal(expected[0], chunked[0])
    assert np.allclose(expected[1], chunked[1], atol=1e-6)


def test_pca_whiten_has_unit_variance_and_truncates():
    rng = np.random.default_rng(5)
    matrix = rng.standard_normal((30, 10)).astype(np.float32) * 3 + 7
    out = vectors.pca_whiten(matrix, 4)
    assert out.shape == (30, 4)
    assert out.dtype == np.float32
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(out.std(axis=0, ddof=1), 1.0, atol=1e-4)
    assert vectors.pca_whiten(matrix, 100).shape == (30, 10)
    small = rng.standard_normal((3, 8)).astype(np.float32)
    assert vectors.pca_whiten(small, 5).shape == (3, 2)


def test_pca_whiten_degenerate_inputs_return_copy():
    single = np.array([[1.0, 2.0, 3.0]], np.float32)
    out = vectors.pca_whiten(single, 2)
    assert out.shape == single.shape
    assert np.array_equal(out, single)
    assert out is not single
    matrix = np.arange(24, dtype=np.float32).reshape(6, 4)
    assert np.array_equal(vectors.pca_whiten(matrix, 0), matrix)
    assert np.array_equal(vectors.pca_whiten(matrix, -3), matrix)


def test_pca_whiten_is_deterministic():
    matrix = np.random.default_rng(2).standard_normal((12, 6))
    first = vectors.pca_whiten(matrix, 3)
    second = vectors.pca_whiten(matrix, 3)
    assert np.array_equal(first, second)


def test_pca_project_is_centered():
    rng = np.random.default_rng(9)
    matrix = rng.standard_normal((40, 12)) + 5.0
    out = vectors.pca_project(matrix, 2)
    assert out.shape == (40, 2)
    assert out.dtype == np.float32
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-5)
    assert vectors.pca_project(matrix, 100).shape == (40, 12)
    assert vectors.pca_project(np.zeros((1, 5), np.float32), 2).shape == (
        1,
        2,
    )
    assert vectors.pca_project(np.zeros((0, 5), np.float32), 2).shape == (
        0,
        2,
    )


def test_silhouette_prefers_separated_blobs(ca_fakes):
    matrix, labels = ca_fakes.make_embeddings(
        n_per_cluster=25, n_clusters=3, dim=8
    )
    score = vectors.silhouette_score(
        matrix, labels, 500, np.random.default_rng(0)
    )
    rng = np.random.default_rng(0)
    shuffled = rng.integers(0, 3, size=len(labels))
    random_score = vectors.silhouette_score(
        matrix, shuffled, 500, np.random.default_rng(0)
    )
    assert 0.7 < score <= 1.0
    assert random_score < score


def test_silhouette_degenerate_inputs_return_minus_one():
    matrix = np.eye(4, dtype=np.float32)
    assert vectors.silhouette_score(matrix, [0, 0, 0, 0], 10, None) == -1.0
    empty = np.zeros((0, 3), np.float32)
    assert vectors.silhouette_score(empty, [], 10, None) == -1.0
    assert vectors.silhouette_score(matrix[:1], [0], 10, None) == -1.0
    assert vectors.silhouette_score(matrix, [0, 1], 10, None) == -1.0


def test_silhouette_sampling_is_reproducible(ca_fakes):
    matrix, labels = ca_fakes.make_embeddings(
        n_per_cluster=40, n_clusters=2, dim=8
    )
    first = vectors.silhouette_score(
        matrix, labels, 60, np.random.default_rng(4)
    )
    second = vectors.silhouette_score(
        matrix, labels, 60, np.random.default_rng(4)
    )
    assert first == pytest.approx(second)
    assert 0.0 < first <= 1.0


def test_encode_labels_is_sorted_and_dense():
    codes, names = vectors.encode_labels(["car", "person", "car", "bus"])
    assert names == ["bus", "car", "person"]
    assert codes.dtype == np.int32
    assert codes.tolist() == [1, 2, 1, 0]


def test_encode_labels_empty():
    codes, names = vectors.encode_labels([])
    assert names == []
    assert codes.shape == (0,)


def test_entropy_from_counts_is_normalized():
    assert vectors.entropy_from_counts([5, 5]) == pytest.approx(1.0)
    assert vectors.entropy_from_counts([7]) == pytest.approx(0.0)
    assert vectors.entropy_from_counts([]) == pytest.approx(0.0)
    assert vectors.entropy_from_counts([0, 0]) == pytest.approx(0.0)
    assert vectors.entropy_from_counts([2, 0, 2]) == pytest.approx(1.0)
    value = vectors.entropy_from_counts([3, 1])
    assert value == pytest.approx(0.8112781, abs=1e-5)
