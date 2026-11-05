"""Clustering: k-means, agglomerative fallback and cluster metrics.

The clustering is done in the analysis space (matrix_space, typically
PCA whitened features), while the human readable cosine metrics - mean
intra cluster cosine, distance to the nearest other centroid - are
computed in the raw normalized DINOv2 space (matrix_raw), which is the
space the scatter plot and the duplicate stage speak about.

The output is deterministic for a fixed seed: k-means++ initialization,
chunked assignment and the empty cluster reseeding all draw from one
numpy generator.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import AnalysisOptions
from ..types import ClusterInfo, ProgressFn, SampleSpec
from . import vectors

__all__ = ["auto_k", "kmeans", "run_clustering"]

#: Preferred amount of rows of one k-means assignment block.
_ASSIGN_CHUNK = 2048
#: Temporary block size (float32 elements, ~32 MB).
_BLOCK_ELEMENTS = 8_000_000
#: Above this sample count the agglomerative path falls back to k-means.
_AGGLOMERATIVE_MAX = 5000
#: Average linkage cosine distance threshold of the flat cut.
_AGGLOMERATIVE_THRESHOLD = 0.15
#: Amount of representative samples per cluster.
_REPRESENTATIVES = 3
#: Clusters up to this size get an exact pairwise mean cosine.
_SMALL_CLUSTER = 50
#: Dominant share below this value hints at a potential new category.
_NEW_CATEGORY_SHARE = 0.4
#: Mean maximal cosine to the known class centroids below this value
#: marks a cluster as far from every known category.
_NEW_CATEGORY_COS = 0.5
#: Minimal size of the far-from-classes new category rule.
_NEW_CATEGORY_MIN_SIZE = 5


def _squared_distances(
    block: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    """Return the squared Euclidean distances of block to centroids."""

    left_sq = np.einsum("ij,ij->i", block, block)[:, None]
    right_sq = np.einsum("ij,ij->i", centroids, centroids)[None, :]
    squared = left_sq + right_sq - 2.0 * (block @ centroids.T)
    return np.maximum(squared, 0.0)


def _assign(
    array: np.ndarray, centroids: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Assign every row to its nearest centroid, block by block."""

    count = int(array.shape[0])
    clusters = int(centroids.shape[0])
    labels = np.empty(count, dtype=np.int32)
    inertia = 0.0
    chunk = max(
        1, min(_ASSIGN_CHUNK, _BLOCK_ELEMENTS // max(clusters, 1))
    )
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        squared = _squared_distances(array[start:stop], centroids)
        chosen = np.argmin(squared, axis=1)
        labels[start:stop] = chosen.astype(np.int32)
        rows = np.arange(stop - start)
        inertia += float(squared[rows, chosen].sum())
    return labels, inertia


def _update(
    array: np.ndarray,
    labels: np.ndarray,
    clusters: int,
    previous: np.ndarray,
) -> np.ndarray:
    """Return the mean centroid of every non empty cluster."""

    centroids = np.asarray(previous, dtype=np.float32).copy()
    for index in range(int(clusters)):
        mask = labels == index
        if np.any(mask):
            centroids[index] = array[mask].mean(
                axis=0, dtype=np.float64
            ).astype(np.float32)
    return centroids


def _reseed(
    array: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    empty_clusters: Sequence[int],
) -> np.ndarray:
    """Move the farthest points into the empty clusters.

    Only points whose current cluster keeps at least one other member
    are moved, so reseeding never empties another cluster.
    """

    updated = labels.copy()
    counts = np.bincount(updated, minlength=int(centroids.shape[0]))
    difference = array - centroids[updated]
    distances = np.einsum("ij,ij->i", difference, difference)
    order = np.argsort(-distances, kind="stable")
    used = set()
    for cluster in empty_clusters:
        chosen = -1
        for candidate in order:
            node = int(candidate)
            if node in used:
                continue
            if counts[updated[node]] <= 1:
                continue
            chosen = node
            break
        if chosen < 0:
            break
        counts[updated[chosen]] -= 1
        updated[chosen] = int(cluster)
        counts[int(cluster)] += 1
        used.add(chosen)
    return updated


def _kmeans_plus_plus(
    array: np.ndarray, clusters: int, rng: np.random.Generator
) -> np.ndarray:
    """Return the k-means++ initial centroids."""

    count = int(array.shape[0])
    centroids = np.empty((int(clusters), array.shape[1]), np.float32)
    first = int(rng.integers(count))
    centroids[0] = array[first]
    difference = array - centroids[0]
    closest = np.einsum("ij,ij->i", difference, difference)
    for index in range(1, int(clusters)):
        total = float(closest.sum())
        if total <= 0.0:
            pick = int(rng.integers(count))
        else:
            pick = int(rng.choice(count, p=closest / total))
        centroids[index] = array[pick]
        difference = array - centroids[index]
        distances = np.einsum("ij,ij->i", difference, difference)
        closest = np.minimum(closest, distances)
    return centroids


def _kmeans_once(
    array: np.ndarray,
    clusters: int,
    rng: np.random.Generator,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run one k-means restart and return (labels, centroids, inertia)."""

    centroids = _kmeans_plus_plus(array, clusters, rng)
    labels, inertia = _assign(array, centroids)
    iterations = max(1, int(max_iter))
    for _ in range(iterations - 1):
        new_centroids = _update(array, labels, clusters, centroids)
        counts = np.bincount(labels, minlength=int(clusters))
        empty = [int(index) for index in np.flatnonzero(counts == 0)]
        if empty:
            labels = _reseed(array, labels, centroids, empty)
            new_centroids = _update(
                array, labels, clusters, new_centroids
            )
        shift = float(np.linalg.norm(new_centroids - centroids))
        new_labels, new_inertia = _assign(array, new_centroids)
        changed = not np.array_equal(new_labels, labels)
        centroids = new_centroids
        labels, inertia = new_labels, new_inertia
        if shift <= float(tol) or not changed:
            break
    return labels, centroids, float(inertia)


def kmeans(
    matrix: np.ndarray,
    k: int,
    seed: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return the k-means labels, centroids and inertia.

    Args:
        matrix: (n, dim) feature matrix (the analysis space).
        k: Requested amount of clusters.  k <= 1 yields one cluster,
            k >= n puts every sample in its own cluster.
        seed: Seed of the k-means++ draws and of the restarts.
        n_init: Amount of restarts; the lowest inertia wins.
        max_iter: Maximal amount of Lloyd iterations per restart.
        tol: Centroid shift (L2) below which a restart converges.

    Returns:
        A tuple (labels int32 (n,), centroids float32 (k, dim), inertia
        as float).
    """

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("matrix must be 2-D")
    count, width = int(array.shape[0]), int(array.shape[1])
    clusters = int(k)
    if count == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros((0, width), dtype=np.float32),
            0.0,
        )
    if clusters <= 1:
        centroid = array.mean(axis=0, dtype=np.float64)
        centroid = centroid.astype(np.float32)[None, :]
        labels = np.zeros(count, dtype=np.int32)
        squared = _squared_distances(array, centroid)
        inertia = float(squared.sum())
        return labels, centroid, inertia
    if clusters >= count:
        labels = np.arange(count, dtype=np.int32)
        return labels, array.copy(), 0.0
    generator = np.random.default_rng(int(seed))
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for _ in range(max(1, int(n_init))):
        candidate = _kmeans_once(
            array, clusters, generator, max_iter, tol
        )
        if best is None or candidate[2] < best[2]:
            best = candidate
    assert best is not None
    return best


def auto_k(
    matrix: np.ndarray,
    options: AnalysisOptions,
    rng: np.random.Generator,
    progress: Optional[ProgressFn] = None,
) -> Tuple[int, Dict[int, float]]:
    """Return the automatically selected cluster count.

    Candidate k values are {2, 3} plus range(4, k_max + 1, step) with
    k_max = min(30, max(2, int(sqrt(n / 2)))) and
    step = max(1, k_max // 10); candidates that reach the sample count
    are dropped.  Every candidate is scored with k-means (n_init = 3)
    and the silhouette of the analysis space; the best (then smallest)
    k wins.

    Args:
        matrix: (n, dim) analysis space matrix.
        options: Analysis options (seed).
        rng: Generator used by the silhouette sampling.
        progress: Optional pipeline progress callback.

    Returns:
        A pair (best k, mapping k to its mean silhouette).  Less than
        three samples yield (1, {}).
    """

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("matrix must be 2-D")
    count = int(array.shape[0])
    if count < 3:
        return 1, {}
    k_max = min(30, max(2, int(np.sqrt(count / 2.0))))
    step = max(1, k_max // 10)
    candidates = [2, 3] + list(range(4, k_max + 1, step))
    candidates = sorted(
        {int(item) for item in candidates if 2 <= int(item) < count}
    )
    if not candidates:
        return 1, {}
    scores: Dict[int, float] = {}
    total = len(candidates)
    for position, candidate in enumerate(candidates):
        if progress is not None:
            progress(
                "analyze",
                position,
                total,
                "自动选择簇数：评估 k={}".format(candidate),
            )
        labels, _, _ = kmeans(
            array, candidate, seed=int(options.seed), n_init=3
        )
        scores[candidate] = vectors.silhouette_score(
            array,
            labels,
            sample_size=min(2000, count),
            rng=rng,
        )
    best = max(scores, key=lambda item: (scores[item], -item))
    if progress is not None:
        progress(
            "analyze",
            total,
            total,
            "自动选择簇数完成：k={}".format(best),
        )
    return int(best), scores


def _protected_unit(rows: np.ndarray) -> np.ndarray:
    """Return row wise unit vectors with a safe zero row replacement."""

    array = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, np.float32(1.0))
    unit = (array / safe).astype(np.float32)
    zero = np.flatnonzero(np.linalg.norm(array, axis=1) <= 1e-12)
    if zero.size:
        unit = unit.copy()
        unit[zero] = np.float32(0.0)
        unit[zero, 0] = np.float32(1.0)
    return unit


def _agglomerative_labels(space: np.ndarray) -> np.ndarray:
    """Return flat agglomerative cluster labels (cosine, average link)."""

    from scipy.cluster.hierarchy import fcluster, linkage

    unit = _protected_unit(space)
    tree = linkage(unit, metric="cosine", method="average")
    raw = fcluster(
        tree, t=_AGGLOMERATIVE_THRESHOLD, criterion="distance"
    )
    return (np.asarray(raw, dtype=np.int32) - 1).astype(np.int32)


def _labels_for_scope(
    space: np.ndarray,
    options: AnalysisOptions,
    rng: np.random.Generator,
    progress: Optional[ProgressFn],
) -> Tuple[np.ndarray, List[str]]:
    """Return the cluster labels of one scope plus the warnings."""

    count = int(space.shape[0])
    warnings: List[str] = []
    algorithm = str(options.cluster_algo)
    if algorithm == "agglomerative":
        if count <= _AGGLOMERATIVE_MAX:
            return _agglomerative_labels(space), warnings
        warnings.append(
            "样本数 {} 超过 {}，层次聚类已回退为 k-means 自动簇数".format(
                count, _AGGLOMERATIVE_MAX
            )
        )
        algorithm = "kmeans-auto"
    requested = int(options.cluster_k)
    if algorithm == "kmeans-manual" and requested > 0:
        clusters = min(requested, count)
        if clusters != requested:
            warnings.append(
                "手动簇数 {} 超过样本数，已收敛为 {}".format(
                    requested, clusters
                )
            )
    else:
        if algorithm == "kmeans-manual":
            warnings.append("手动簇数为 0，已改为自动选择簇数")
        clusters, _ = auto_k(space, options, rng, progress)
        if clusters <= 1:
            warnings.append(
                "自动簇数为 1：样本数 {} 不足以自动选择簇数".format(count)
            )
    labels, _, _ = kmeans(
        space, clusters, seed=int(options.seed), n_init=10
    )
    return labels.astype(np.int32), warnings


def _group_centroids(
    unit: np.ndarray, labels: np.ndarray
) -> Dict[int, np.ndarray]:
    """Return the normalized raw space centroid of every cluster."""

    centroids: Dict[int, np.ndarray] = {}
    for cluster in np.unique(labels):
        key = int(cluster)
        centroid = unit[labels == key].mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-12:
            centroids[key] = (centroid / norm).astype(np.float32)
        else:
            centroids[key] = np.zeros(
                unit.shape[1], dtype=np.float32
            )
    return centroids


def _class_centroids(
    samples: Sequence[SampleSpec], unit: np.ndarray
) -> Dict[str, np.ndarray]:
    """Return the normalized raw space centroid of every label."""

    grouped: Dict[str, List[int]] = {}
    for index, sample in enumerate(samples):
        grouped.setdefault(str(sample.label), []).append(int(index))
    result: Dict[str, np.ndarray] = {}
    for label, nodes in grouped.items():
        centroid = unit[np.asarray(nodes)].mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-12:
            result[label] = (centroid / norm).astype(np.float32)
        else:
            result[label] = np.zeros(unit.shape[1], dtype=np.float32)
    return result


def _dominant(distribution: Dict[str, int]) -> str:
    """Return the dominant label of a distribution."""

    if not distribution:
        return ""
    ordered = sorted(
        distribution.items(), key=lambda item: (-item[1], item[0])
    )
    return str(ordered[0][0])


def _build_infos(
    samples: Sequence[SampleSpec],
    options: AnalysisOptions,
    unit: np.ndarray,
    labels: np.ndarray,
    centroids: Dict[int, np.ndarray],
    classes: Dict[str, np.ndarray],
) -> Tuple[List[ClusterInfo], Dict[int, int]]:
    """Return the ClusterInfo list and the old to new cluster mapping."""

    scope = str(samples[0].scope)
    sizes = {
        int(cluster): int(np.sum(labels == cluster))
        for cluster in np.unique(labels)
    }
    order = sorted(sizes, key=lambda item: (-sizes[item], item))
    remap = {old: new for new, old in enumerate(order)}
    class_stack = (
        np.vstack(list(classes.values()))
        if classes
        else np.zeros((0, unit.shape[1]), np.float32)
    )
    infos: List[ClusterInfo] = []
    for old in order:
        nodes = np.flatnonzero(labels == old)
        size = int(len(nodes))
        member_unit = unit[nodes]
        own = centroids[old]
        counter = Counter(str(samples[int(node)].label) for node in nodes)
        distribution = {
            label: int(value)
            for label, value in sorted(
                counter.items(), key=lambda item: (-item[1], item[0])
            )
        }
        dominant = _dominant(distribution)
        purity = (
            float(distribution.get(dominant, 0)) / float(size)
            if size
            else 0.0
        )
        own_similarity = member_unit @ own
        mean_centroid_dist = float(np.mean(1.0 - own_similarity))
        if size <= 1:
            mean_intra = 1.0
        elif size <= _SMALL_CLUSTER:
            similarity = member_unit @ member_unit.T
            mean_intra = float(
                (similarity.sum() - float(size)) / (size * (size - 1))
            )
        else:
            mean_intra = float(np.mean(own_similarity))
        if len(order) > 1:
            others = np.vstack(
                [centroids[item] for item in order if item != old]
            )
            nearest = others[int(np.argmax(others @ own))]
            nearest_cos = float(np.mean(member_unit @ nearest))
        else:
            nearest_cos = 0.0
        if size >= _NEW_CATEGORY_MIN_SIZE and class_stack.size:
            max_cos = (member_unit @ class_stack.T).max(axis=1)
            far_from_classes = float(np.mean(max_cos)) < _NEW_CATEGORY_COS
        else:
            far_from_classes = False
        flags: List[str] = []
        if (
            purity < float(options.purity_threshold)
            and size >= int(options.min_cluster_size)
        ):
            flags.append("mixed_labels")
        if (
            purity < _NEW_CATEGORY_SHARE
            and size >= int(options.min_cluster_size)
        ) or far_from_classes:
            flags.append("new_category_candidate")
        ranking = np.argsort(-own_similarity, kind="stable")
        representatives = tuple(
            str(samples[int(nodes[int(position)])].sample_id)
            for position in ranking[:_REPRESENTATIVES]
        )
        infos.append(
            ClusterInfo(
                cluster_id=int(remap[old]),
                scope=scope,
                size=size,
                label_distribution=distribution,
                purity=round(purity, 4),
                entropy=round(
                    vectors.entropy_from_counts(
                        list(distribution.values())
                    ),
                    4,
                ),
                dominant_label=dominant,
                mean_intra_cos=round(mean_intra, 4),
                nearest_cluster_cos=round(nearest_cos, 4),
                representatives=representatives,
                flags=tuple(flags),
                mean_centroid_dist=round(mean_centroid_dist, 4),
            )
        )
    return infos, remap


def _metrics(
    labels: np.ndarray,
    space: np.ndarray,
    infos: Sequence[ClusterInfo],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Return the metrics dictionary of one scope."""

    count = int(space.shape[0])
    clusters = len(infos)
    if not infos:
        return {
            "k": 0,
            "silhouette": -1.0,
            "purity_mean": 1.0,
            "purity_weighted": 1.0,
            "clusters": 0,
            "noise_ratio": 0.0,
        }
    silhouette = vectors.silhouette_score(
        space, labels, sample_size=min(2000, count), rng=rng
    )
    total = float(sum(info.size for info in infos))
    weighted = (
        sum(float(info.size) * float(info.purity) for info in infos)
        / total
        if total
        else 0.0
    )
    plain = sum(float(info.purity) for info in infos) / float(clusters)
    return {
        "k": int(clusters),
        "silhouette": round(float(silhouette), 4),
        "purity_mean": round(plain, 4),
        "purity_weighted": round(weighted, 4),
        "clusters": int(clusters),
        "noise_ratio": 0.0,
    }


def run_clustering(
    samples: Sequence[SampleSpec],
    matrix_raw: np.ndarray,
    matrix_space: np.ndarray,
    options: AnalysisOptions,
    rng: np.random.Generator,
    progress: Optional[ProgressFn] = None,
) -> Tuple[
    List[ClusterInfo],
    Dict[str, int],
    np.ndarray,
    Dict[str, Any],
    List[str],
]:
    """Run the clustering stage of one analysis scope.

    Args:
        samples: Samples of one scope, in matrix row order.
        matrix_raw: (n, dim) raw normalized features (display space).
        matrix_space: (n, dim) analysis space used by the clustering.
        options: Analysis options.
        rng: Generator used by the silhouette sampling.
        progress: Optional pipeline progress callback.

    Returns:
        A tuple (clusters, cluster_of, scatter_xy, metrics, warnings):
        ClusterInfo list ordered by size descending, sample_id to
        cluster_id map, the 2-D PCA scatter of the raw features, the
        metrics dictionary and human readable warnings.
    """

    raw = np.asarray(matrix_raw, dtype=np.float32)
    space = np.asarray(matrix_space, dtype=np.float32)
    count = len(samples)
    if raw.ndim != 2 or space.ndim != 2:
        raise ValueError("feature matrices must be 2-D")
    if raw.shape[0] != count or space.shape[0] != count:
        raise ValueError("feature matrix rows must match samples")
    if count == 0:
        metrics = {
            "k": 0,
            "silhouette": -1.0,
            "purity_mean": 1.0,
            "purity_weighted": 1.0,
            "clusters": 0,
            "noise_ratio": 0.0,
        }
        return (
            [],
            {},
            np.zeros((0, 2), dtype=np.float32),
            metrics,
            ["没有可分析的样本"],
        )
    unit = vectors.l2_normalize(raw)
    if count == 1:
        sample = samples[0]
        info = ClusterInfo(
            cluster_id=0,
            scope=str(sample.scope),
            size=1,
            label_distribution={str(sample.label): 1},
            purity=1.0,
            entropy=0.0,
            dominant_label=str(sample.label),
            mean_intra_cos=1.0,
            nearest_cluster_cos=0.0,
            representatives=(str(sample.sample_id),),
            flags=(),
            mean_centroid_dist=0.0,
        )
        metrics = {
            "k": 1,
            "silhouette": -1.0,
            "purity_mean": 1.0,
            "purity_weighted": 1.0,
            "clusters": 1,
            "noise_ratio": 0.0,
        }
        scatter = np.zeros((1, 2), dtype=np.float32)
        warnings = ["仅有 1 个样本，输出单簇"]
        return (
            [info],
            {str(sample.sample_id): 0},
            scatter,
            metrics,
            warnings,
        )

    labels, warnings = _labels_for_scope(space, options, rng, progress)
    centroids = _group_centroids(unit, labels)
    classes = _class_centroids(samples, unit)
    infos, remap = _build_infos(
        samples, options, unit, labels, centroids, classes
    )
    cluster_of = {
        str(samples[index].sample_id): int(remap[int(labels[index])])
        for index in range(count)
    }
    metrics = _metrics(labels, space, infos, rng)
    scatter = vectors.pca_project(raw, 2)
    if progress is not None:
        progress(
            "analyze",
            count,
            count,
            "聚类完成：{} 个簇".format(len(infos)),
        )
    return infos, cluster_of, scatter, metrics, warnings
