"""Tests of the duplicate and near duplicate detection."""

import math

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import types
from anylabeling.custom.cluster_analysis.analysis import duplicates
from anylabeling.custom.cluster_analysis.config import AnalysisOptions


def _sample(
    index,
    label="person",
    scope=types.SCOPE_OBJECT,
    bbox=(0.0, 0.0, 10.0, 10.0),
    relpath=None,
):
    relpath = relpath or "img_{:03d}.jpg".format(index)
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
        bbox=tuple(float(value) for value in bbox),
    )


def _options(**kwargs):
    return AnalysisOptions(**kwargs)


def _bruteforce_groups(similarity, threshold):
    count = similarity.shape[0]
    parent = list(range(count))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left in range(count):
        for right in range(left + 1, count):
            if similarity[left, right] >= threshold:
                root_left = find(left)
                root_right = find(right)
                if root_left != root_right:
                    parent[root_right] = root_left
    components = {}
    for node in range(count):
        components.setdefault(find(node), []).append(node)
    groups = [
        sorted(nodes)
        for nodes in components.values()
        if len(nodes) >= 2
    ]
    groups.sort(key=lambda nodes: (-len(nodes), nodes[0]))
    return groups


def _planted_matrix(seed=23, groups=6, per_group=5, dim=16, spread=0.03):
    rng = np.random.default_rng(seed)
    bases = rng.standard_normal((groups, dim)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    rows = []
    labels = []
    for base_index in range(groups):
        for copy_index in range(per_group):
            noise = rng.standard_normal(dim).astype(np.float32)
            rows.append(bases[base_index] + noise * spread)
            labels.append("cls{}".format(copy_index % 2))
    matrix = np.asarray(rows, np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix, labels


def test_embedding_groups_match_bruteforce():
    matrix, labels = _planted_matrix()
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    options = _options(knn_k=len(samples) - 1, dup_threshold=0.95)
    groups = duplicates.find_duplicates(samples, matrix, options)
    similarity = matrix @ matrix.T
    expected = _bruteforce_groups(similarity, 0.95)
    assert [len(group.members) for group in groups] == [
        len(nodes) for nodes in expected
    ]
    assert [group.group_id for group in groups] == list(range(len(groups)))
    for group, nodes in zip(groups, expected):
        expected_ids = [samples[node].sample_id for node in nodes]
        assert list(group.members) == expected_ids
        assert group.kind == "embedding"
        assert group.scope == types.SCOPE_OBJECT
        assert group.cross_class is True
        inside = similarity[np.ix_(nodes, nodes)]
        off_diagonal = inside[~np.eye(len(nodes), dtype=bool)]
        assert group.min_sim == pytest.approx(off_diagonal.min(), abs=1e-5)
        assert group.max_sim == pytest.approx(off_diagonal.max(), abs=1e-5)


def test_representative_has_best_average_similarity():
    matrix, labels = _planted_matrix(seed=31, groups=1, per_group=6)
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    options = _options(knn_k=len(samples) - 1, dup_threshold=0.95)
    group = duplicates.find_duplicates(samples, matrix, options)[0]
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    nodes = [
        index
        for index, sample in enumerate(samples)
        if sample.sample_id in group.members
    ]
    similarity = unit @ unit.T
    averages = [
        (similarity[node, nodes].sum() - 1.0) / (len(nodes) - 1)
        for node in nodes
    ]
    winner = nodes[int(np.argmax(averages))]
    assert group.representative == samples[winner].sample_id


def test_chained_similarity_merges_into_one_group():
    step = math.acos(0.96)
    matrix = np.array(
        [
            [1.0, 0.0],
            [math.cos(step), math.sin(step)],
            [math.cos(2 * step), math.sin(2 * step)],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    samples = [
        _sample(0, "a"),
        _sample(1, "b"),
        _sample(2, "a"),
        _sample(3, "a"),
    ]
    groups = duplicates.find_duplicates(
        samples, matrix, _options(knn_k=3, dup_threshold=0.95)
    )
    assert len(groups) == 1
    group = groups[0]
    assert list(group.members) == [samples[i].sample_id for i in (0, 1, 2)]
    assert group.min_sim == pytest.approx(0.96, abs=1e-5)
    assert group.max_sim == pytest.approx(0.96, abs=1e-5)
    assert group.labels == {"a": 2, "b": 1}
    assert group.cross_class is True
    assert group.representative == samples[1].sample_id


def test_representative_tie_uses_larger_bbox():
    matrix = np.array([[1.0, 0.0], [1.0, 0.0]], np.float32)
    small = _sample(0, "a", bbox=(0.0, 0.0, 2.0, 2.0))
    big = _sample(1, "a", bbox=(0.0, 0.0, 8.0, 8.0))
    groups = duplicates.find_duplicates(
        [small, big], matrix, _options(knn_k=1, dup_threshold=0.9)
    )
    assert len(groups) == 1
    assert groups[0].representative == big.sample_id


def test_less_than_two_samples_returns_empty():
    one = [_sample(0)]
    assert duplicates.find_duplicates(
        one, np.ones((1, 4), np.float32), _options()
    ) == []
    empty = np.zeros((0, 4), np.float32)
    assert duplicates.find_duplicates([], empty, _options()) == []


def test_orthogonal_samples_have_no_group():
    matrix = np.eye(4, dtype=np.float32)
    samples = [_sample(i) for i in range(4)]
    groups = duplicates.find_duplicates(
        samples, matrix, _options(knn_k=3, dup_threshold=0.95)
    )
    assert groups == []


def test_exact_file_groups_are_appended():
    matrix = np.eye(5, dtype=np.float32)
    relpaths = ["a.jpg", "a.jpg", "b.jpg", "c.jpg", "c.jpg"]
    samples = [
        _sample(index, relpath=relpaths[index]) for index in range(5)
    ]
    sha_map = {
        "a.jpg": "aaa",
        "b.jpg": "bbb",
        "c.jpg": "aaa",
    }
    groups = duplicates.find_duplicates(
        samples,
        matrix,
        _options(knn_k=2, dup_threshold=0.95),
        image_sha1_by_relpath=sha_map,
    )
    assert len(groups) == 1
    group = groups[0]
    assert group.group_id == 0
    assert group.kind == "exact-file"
    assert group.scope == types.SCOPE_OBJECT
    assert list(group.members) == [
        samples[index].sample_id for index in (0, 1, 3, 4)
    ]
    assert group.min_sim == 1.0
    assert group.max_sim == 1.0
    assert group.representative == samples[0].sample_id
    assert group.cross_class is False


def test_exact_and_embedding_groups_merge_by_image():
    matrix = np.eye(6, dtype=np.float32)
    matrix[4] = matrix[0]
    matrix[5] = matrix[0]
    relpaths = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"]
    samples = [
        _sample(index, relpath=relpaths[index]) for index in range(6)
    ]
    sha_map = {"a.jpg": "same", "b.jpg": "same"}
    groups = duplicates.find_duplicates(
        samples,
        matrix,
        _options(knn_k=5, dup_threshold=0.95),
        image_sha1_by_relpath=sha_map,
    )
    assert len(groups) == 1
    group = groups[0]
    assert group.kind == "embedding"
    assert list(group.members) == [
        samples[index].sample_id for index in (0, 1, 4, 5)
    ]
    assert group.labels == {"person": 4}
    assert group.cross_class is False
    assert group.min_sim == 1.0
    assert group.max_sim == 1.0
    assert group.representative == samples[0].sample_id


def test_background_scope_is_preserved():
    matrix = np.array([[1.0, 0.0], [1.0, 0.0]], np.float32)
    samples = [
        _sample(index, scope=types.SCOPE_BACKGROUND) for index in range(2)
    ]
    group = duplicates.find_duplicates(
        samples,
        matrix,
        _options(knn_k=1, dup_threshold=0.9),
        image_sha1_by_relpath={"img_000.jpg": "x", "img_001.jpg": "x"},
    )[0]
    assert group.scope == types.SCOPE_BACKGROUND
    assert group.kind == "embedding"


def test_groups_sharing_an_image_are_merged():
    matrix = np.eye(4, dtype=np.float32)
    matrix[2] = matrix[0]
    matrix[3] = matrix[1]
    relpaths = ["a.jpg", "a.jpg", "b.jpg", "c.jpg"]
    samples = [
        _sample(index, relpath=relpaths[index]) for index in range(4)
    ]
    groups = duplicates.find_duplicates(
        samples, matrix, _options(knn_k=1, dup_threshold=0.95)
    )
    assert len(groups) == 1
    group = groups[0]
    assert list(group.members) == [
        samples[index].sample_id for index in (0, 1, 2, 3)
    ]
    assert group.labels == {"person": 4}
    assert group.min_sim == 1.0
    assert group.max_sim == 1.0


def test_group_of_one_picture_is_dropped():
    matrix = np.array([[1.0, 0.0], [1.0, 0.0]], np.float32)
    samples = [
        _sample(0, relpath="same.jpg"),
        _sample(1, relpath="same.jpg"),
    ]
    assert duplicates.find_duplicates(
        samples, matrix, _options(knn_k=1, dup_threshold=0.9)
    ) == []


def test_merged_groups_are_ordered_by_picture_count():
    matrix = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        np.float32,
    )
    relpaths = ["a.jpg", "b.jpg", "c.jpg", "x.jpg", "x.jpg", "y.jpg"]
    samples = [
        _sample(index, relpath=relpaths[index]) for index in range(6)
    ]
    groups = duplicates.find_duplicates(
        samples, matrix, _options(knn_k=2, dup_threshold=0.95)
    )
    assert [group.group_id for group in groups] == [0, 1]
    assert [len(group.members) for group in groups] == [3, 3]
    assert list(groups[0].members) == [
        samples[index].sample_id for index in (0, 1, 2)
    ]
    assert list(groups[1].members) == [
        samples[index].sample_id for index in (3, 4, 5)
    ]


def test_threshold_preview_can_drop_one_picture_groups():
    matrix = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        np.float32,
    )
    samples = [
        _sample(0, relpath="a.jpg"),
        _sample(1, relpath="a.jpg"),
        _sample(2, relpath="b.jpg"),
        _sample(3, relpath="c.jpg"),
    ]
    options = _options(knn_k=1, dup_threshold=0.95)
    assert duplicates.threshold_preview(
        matrix, options, (0.95,)
    ) == {0.95: 4}
    assert duplicates.threshold_preview(
        matrix, options, (0.95,), samples=samples
    ) == {0.95: 2}


def test_find_duplicates_is_reproducible():
    matrix, labels = _planted_matrix(seed=41)
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    options = _options(knn_k=7, dup_threshold=0.95)
    first = duplicates.find_duplicates(samples, matrix, options)
    second = duplicates.find_duplicates(samples, matrix, options)
    assert first == second


def test_threshold_preview_is_monotone_and_counts_members():
    matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    samples = [_sample(i) for i in range(5)]
    options = _options(knn_k=4)
    thresholds = (0.5, 0.9, 0.95, 0.99)
    preview = duplicates.threshold_preview(matrix, options, thresholds)
    assert list(preview) == [0.5, 0.9, 0.95, 0.99]
    assert preview[0.5] == 3
    assert preview[0.9] == 3
    values = [preview[value] for value in thresholds]
    assert values == sorted(values, reverse=True)
    members = sum(
        len(group.members)
        for group in duplicates.find_duplicates(samples, matrix, options)
    )
    assert preview[0.9] == members


def test_threshold_preview_small_input():
    options = _options()
    single = np.zeros((1, 3), np.float32)
    assert duplicates.threshold_preview(single, options, (0.9,)) == {0.9: 0}
    empty = np.zeros((0, 3), np.float32)
    assert duplicates.threshold_preview(empty, options, ()) == {}
