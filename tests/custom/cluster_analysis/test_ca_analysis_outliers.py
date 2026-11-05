"""Tests of the class consistency / outlier stage."""

import math
from collections import Counter

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import types
from anylabeling.custom.cluster_analysis.analysis import outliers, vectors
from anylabeling.custom.cluster_analysis.config import AnalysisOptions


def _options(**kwargs):
    return AnalysisOptions(**kwargs)


def _sample(index, label):
    relpath = "img_{:03d}.jpg".format(index)
    return types.SampleSpec(
        sample_id=types.make_sample_id(types.SCOPE_OBJECT, relpath, index),
        scope=types.SCOPE_OBJECT,
        kind=types.KIND_TARGET,
        image_path="C:/data/" + relpath,
        image_relpath=relpath,
        label=label,
        bbox=(0.0, 0.0, 10.0, 10.0),
    )


def _unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _make_scope(seed=13, person=15, car=15, bike=3, spread=0.05):
    rng = np.random.default_rng(seed)
    centers = _unit(rng.standard_normal((3, 8)))
    person_center, car_center, bike_center = centers
    rows = []
    labels = []
    for _ in range(person):
        rows.append(person_center + rng.standard_normal(8) * spread)
        labels.append("person")
    for _ in range(car):
        rows.append(car_center + rng.standard_normal(8) * spread)
        labels.append("car")
    for _ in range(bike):
        rows.append(bike_center + rng.standard_normal(8) * spread)
        labels.append("bike")
    if person:
        rows[person - 1] = (
            car_center + rng.standard_normal(8) * spread * 0.5
        )
    matrix = _unit(rows).astype(np.float32)
    return matrix, labels


def _matrix_and_samples():
    matrix, labels = _make_scope()
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    return matrix, labels, samples


def _distances_z(matrix, nodes):
    rows = _unit(matrix[np.asarray(nodes)])
    centroid = rows.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    distances = 1.0 - rows @ centroid
    median = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median)))
    if mad > 0.0:
        z_values = 0.6744897501960817 * (distances - median) / mad
    else:
        deviation = float(distances.std())
        if deviation > 0.0:
            z_values = (distances - distances.mean()) / deviation
        else:
            z_values = np.zeros(distances.shape)
    return distances, z_values


def _bruteforce(samples, matrix, options):
    labels = [sample.label for sample in samples]
    count = len(samples)
    neighbours = min(options.knn_k, count - 1)
    similarity = _unit(matrix) @ _unit(matrix).T
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :neighbours]
    hits = []
    for label in sorted(set(labels)):
        nodes = [index for index, item in enumerate(labels) if item == label]
        if len(nodes) < options.min_class_samples:
            continue
        distances, z_values = _distances_z(matrix, nodes)
        ranking = np.argsort(-distances, kind="stable")
        rank_of = np.empty(len(nodes), dtype=np.int64)
        rank_of[ranking] = np.arange(len(nodes))
        top_count = 0
        if options.outlier_pct > 0.0:
            top_count = max(
                1, int(np.ceil(options.outlier_pct * len(nodes)))
            )
        for position, node in enumerate(nodes):
            counter = {}
            for other in nearest[node]:
                other_label = labels[int(other)]
                counter[other_label] = counter.get(other_label, 0) + 1
            majority = sorted(
                counter.items(), key=lambda item: (-item[1], item[0])
            )[0][0]
            if neighbours >= 3:
                agreement = counter.get(label, 0) / float(neighbours)
            else:
                agreement = -1.0
            flags = []
            if z_values[position] >= options.outlier_z:
                flags.append("centroid_outlier")
            if (
                top_count > 0
                and rank_of[position] < top_count
                and z_values[position] >= 2.0
            ):
                flags.append("outlier_top_pct")
            if 0.0 <= agreement < 0.6:
                flags.append("knn_disagree")
            if (
                "centroid_outlier" in flags
                and "knn_disagree" in flags
            ):
                flags.append("mislabel_suspect")
            if not flags:
                continue
            z_term = min(max(z_values[position], 0.0) / 6.0, 1.0)
            agree_term = 1.0 - agreement if agreement >= 0.0 else 0.0
            hits.append(
                (
                    node,
                    {
                        "flags": flags,
                        "dist": distances[position],
                        "z": z_values[position],
                        "agreement": agreement,
                        "majority": majority,
                        "priority": 0.5 * z_term + 0.5 * agree_term,
                    },
                )
            )
    hits.sort(key=lambda item: (-item[1]["priority"], item[0]))
    return hits


def test_class_stats_match_bruteforce():
    matrix, labels, samples = _matrix_and_samples()
    options = _options(min_class_samples=10)
    stats, counts = outliers.class_stats(samples, matrix, options)
    assert [stat.label for stat in stats] == ["car", "person"]
    assert counts == {"bike": 3, "car": 15, "person": 15}
    for stat in stats:
        nodes = [
            index
            for index, item in enumerate(labels)
            if item == stat.label
        ]
        distances, _ = _distances_z(matrix, nodes)
        assert stat.count == len(nodes)
        assert stat.mean_dist == pytest.approx(distances.mean(), abs=1e-4)
        quantiles = np.percentile(distances, [50, 90, 99])
        assert stat.distance_quantiles["p50"] == pytest.approx(
            quantiles[0], abs=1e-4
        )
        assert stat.distance_quantiles["p90"] == pytest.approx(
            quantiles[1], abs=1e-4
        )
        assert stat.distance_quantiles["p99"] == pytest.approx(
            quantiles[2], abs=1e-4
        )


def test_sample_centroid_stats_skip_small_classes():
    matrix, labels, samples = _matrix_and_samples()
    options = _options(min_class_samples=10)
    stats = outliers.sample_centroid_stats(samples, matrix, options)
    assert len(stats) == 30
    for sample in samples:
        present = sample.sample_id in stats
        assert present == (sample.label != "bike")


def test_find_outliers_matches_bruteforce():
    matrix, labels, samples = _matrix_and_samples()
    options = _options(min_class_samples=10)
    hits = outliers.find_outliers(samples, matrix, options)
    expected = _bruteforce(samples, matrix, options)
    assert [hit.sample_id for hit in hits] == [
        samples[node].sample_id for node, _ in expected
    ]
    for hit, (node, payload) in zip(hits, expected):
        assert hit.label == samples[node].label
        assert hit.centroid_dist == pytest.approx(
            payload["dist"], abs=1e-4
        )
        assert hit.robust_z == pytest.approx(payload["z"], abs=1e-4)
        assert hit.knn_agreement == pytest.approx(
            payload["agreement"], abs=1e-5
        )
        assert hit.knn_majority_label == payload["majority"]
        assert list(hit.flags) == payload["flags"]
        assert hit.priority == pytest.approx(
            payload["priority"], abs=1e-5
        )


def test_mislabeled_sample_is_flagged_as_suspect():
    matrix, labels, samples = _matrix_and_samples()
    options = _options(min_class_samples=10)
    hits = outliers.find_outliers(samples, matrix, options)
    suspected = [
        hit for hit in hits if "mislabel_suspect" in hit.flags
    ]
    assert len(suspected) == 1
    hit = suspected[0]
    assert hit.label == "person"
    assert hit.knn_majority_label == "car"
    assert hit.knn_agreement < 0.6
    assert "centroid_outlier" in hit.flags
    assert hits[0].sample_id == hit.sample_id


def test_small_class_is_never_flagged():
    matrix, labels, samples = _matrix_and_samples()
    options = _options(min_class_samples=10)
    hits = outliers.find_outliers(samples, matrix, options)
    assert all(hit.label != "bike" for hit in hits)


def test_priorities_are_sorted_and_bounded():
    matrix, labels, samples = _matrix_and_samples()
    hits = outliers.find_outliers(
        samples, matrix, _options(min_class_samples=10)
    )
    priorities = [hit.priority for hit in hits]
    assert priorities == sorted(priorities, reverse=True)
    assert all(0.0 <= value <= 1.0 for value in priorities)


def test_knn_label_consistency_reports_majority():
    matrix, labels = _make_scope(person=1, car=5, bike=0)
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    options = _options(knn_k=5)
    consistency = outliers.knn_label_consistency(
        samples, matrix, options
    )
    person = [s for s in samples if s.label == "person"][0]
    agreement, majority = consistency[person.sample_id]
    assert majority == "car"
    assert agreement == pytest.approx(0.0)
    for sample in samples:
        if sample.label != "car":
            continue
        agreement, majority = consistency[sample.sample_id]
        assert majority == "car"
        assert 0.0 < agreement < 1.0


def test_knn_agreement_not_evaluated_below_three_neighbours():
    matrix, labels = _make_scope(person=1, car=5, bike=0)
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    consistency = outliers.knn_label_consistency(
        samples, matrix, _options(knn_k=2)
    )
    assert all(
        agreement == pytest.approx(-1.0)
        for agreement, _ in consistency.values()
    )


def test_zero_mad_falls_back_to_standard_deviation():
    rng = np.random.default_rng(5)
    center = _unit(rng.standard_normal((1, 8)))[0]
    other = _unit(rng.standard_normal((1, 8)))[0]
    rows = [center] * 10 + [other]
    rows += [other + rng.standard_normal(8) * 0.02 for _ in range(5)]
    matrix = _unit(np.asarray(rows)).astype(np.float32)
    labels = ["person"] * 11 + ["car"] * 5
    samples = [_sample(i, labels[i]) for i in range(len(labels))]
    options = _options(min_class_samples=10, outlier_z=3.0)
    hits = outliers.find_outliers(samples, matrix, options)
    moved = [
        hit
        for hit in hits
        if hit.label == "person" and "centroid_outlier" in hit.flags
    ]
    assert moved
    assert moved[0].robust_z == pytest.approx(math.sqrt(10.0), abs=1e-4)


def test_less_than_five_samples_returns_empty():
    matrix, labels, samples = _matrix_and_samples()
    four = samples[:4]
    assert outliers.find_outliers(
        four, matrix[:4], _options(min_class_samples=2)
    ) == []
    assert outliers.find_outliers(
        [], np.zeros((0, 8), np.float32), _options()
    ) == []


def test_empty_classes_yield_empty_stats():
    stats, counts = outliers.class_stats(
        [], np.zeros((0, 4), np.float32), _options()
    )
    assert stats == []
    assert counts == {}



def _blob_scope(ca_fakes, knn_k=5):
    """Return three blobs with one deliberately mislabelled sample."""

    matrix, index_labels = ca_fakes.make_embeddings(
        n_per_cluster=15, n_clusters=3, dim=16, seed=7
    )
    labels = ["cls{}".format(item) for item in index_labels]
    labels[0] = "cls1"
    samples = [_sample(index, labels[index]) for index in range(len(labels))]
    options = _options(knn_k=knn_k, min_class_samples=10)
    hits = outliers.find_outliers(samples, matrix, options)
    return matrix, labels, samples, options, hits


def test_nearest_neighbours_constant_is_exported():
    assert outliers.NEAREST_NEIGHBOURS == 3
    assert "NEAREST_NEIGHBOURS" in outliers.__all__


def test_hits_carry_the_three_nearest_neighbours(ca_fakes):
    matrix, labels, samples, options, hits = _blob_scope(ca_fakes)
    assert hits
    indices, sims = vectors.cosine_knn(matrix, 3)
    by_id = {sample.sample_id: index for index, sample in enumerate(samples)}
    known = set(by_id)
    for hit in hits:
        index = by_id[hit.sample_id]
        assert len(hit.nearest) == outliers.NEAREST_NEIGHBOURS
        assert len(hit.nearest) == len(hit.nearest_sims)
        assert hit.sample_id not in hit.nearest
        assert set(hit.nearest) <= known
        expected_ids = [
            samples[int(other)].sample_id for other in indices[index]
        ]
        expected_sims = [round(float(value), 4) for value in sims[index]]
        assert list(hit.nearest) == expected_ids
        assert list(hit.nearest_sims) == pytest.approx(expected_sims)
        assert list(hit.nearest_sims) == sorted(
            hit.nearest_sims, reverse=True
        )
        assert all(-1.0 <= value <= 1.0 for value in hit.nearest_sims)
        assert 0.0 <= hit.priority <= 1.0


def test_nearest_is_three_even_when_agreement_is_off(ca_fakes):
    matrix, labels, samples, options, hits = _blob_scope(ca_fakes, knn_k=2)
    assert hits
    for hit in hits:
        assert len(hit.nearest) == outliers.NEAREST_NEIGHBOURS
        assert len(hit.nearest_sims) == outliers.NEAREST_NEIGHBOURS
        assert hit.knn_agreement == pytest.approx(-1.0)


def test_knn_label_consistency_matches_manual_cosine_knn(ca_fakes):
    matrix, index_labels = ca_fakes.make_embeddings(
        n_per_cluster=12, n_clusters=3, dim=16
    )
    labels = ["cls{}".format(item) for item in index_labels]
    samples = [_sample(index, labels[index]) for index in range(len(labels))]
    for knn_k in (5, 1):
        options = _options(knn_k=knn_k)
        consistency = outliers.knn_label_consistency(
            samples, matrix, options
        )
        used = min(knn_k, len(samples) - 1)
        indices, _ = vectors.cosine_knn(matrix, used)
        for row, sample in enumerate(samples):
            counted = Counter(
                labels[int(other)] for other in indices[row]
            )
            majority = sorted(
                counted.items(), key=lambda item: (-item[1], item[0])
            )[0][0]
            if used >= 3:
                agreement = counted.get(labels[row], 0) / float(used)
            else:
                agreement = -1.0
            assert consistency[sample.sample_id][0] == pytest.approx(
                agreement
            )
            assert consistency[sample.sample_id][1] == majority


def test_find_outliers_calls_cosine_knn_once(monkeypatch):
    matrix, labels, samples = _matrix_and_samples()
    calls = []
    original = outliers.vectors.cosine_knn

    def counting_cosine_knn(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("knn_label_consistency must not be called")

    monkeypatch.setattr(
        outliers.vectors, "cosine_knn", counting_cosine_knn
    )
    monkeypatch.setattr(outliers, "knn_label_consistency", forbidden)
    hits = outliers.find_outliers(
        samples, matrix, _options(min_class_samples=10)
    )
    assert hits
    assert len(calls) == 1


def test_flags_and_priority_are_unchanged(ca_fakes):
    matrix, labels, samples = _matrix_and_samples()
    options = _options(min_class_samples=10)
    hits = outliers.find_outliers(samples, matrix, options)
    expected = _bruteforce(samples, matrix, options)
    assert [hit.sample_id for hit in hits] == [
        samples[node].sample_id for node, _ in expected
    ]
    for hit, (_, payload) in zip(hits, expected):
        assert list(hit.flags) == payload["flags"]
        assert hit.priority == pytest.approx(
            payload["priority"], abs=1e-5
        )
        assert 0.0 <= hit.priority <= 1.0


def test_outlier_hit_neighbour_fields_are_backward_compatible():
    hit = types.OutlierHit(
        sample_id="object:img.jpg#0",
        label="person",
        centroid_dist=0.5,
        robust_z=4.0,
        knn_agreement=0.2,
        knn_majority_label="car",
        flags=("centroid_outlier",),
        priority=0.5,
    )
    assert hit.nearest == ()
    assert hit.nearest_sims == ()
    assert hit.flags == ("centroid_outlier",)
    assert hit.priority == pytest.approx(0.5)
