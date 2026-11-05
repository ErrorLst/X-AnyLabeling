"""Class consistency analysis: centroid distance, MAD z and kNN labels.

The stage answers a single question per annotated target: does this
sample look like the rest of its class?  Two independent signals are
combined:

* the cosine distance to the class centroid, converted into a robust z
  score with the median absolute deviation (MAD);
* the label agreement with the k nearest neighbours of the whole scope,
  which catches samples that sit inside another class (typically a
  mislabelled target or a hard example).

Only samples with at least one flag are returned; samples of a class
with less than options.min_class_samples members are never flagged.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..config import AnalysisOptions
from ..types import ClassStat, OutlierHit, SampleSpec
from . import vectors

__all__ = [
    "NEAREST_NEIGHBOURS",
    "class_stats",
    "find_outliers",
    "knn_label_consistency",
    "sample_centroid_stats",
]

#: Amount of nearest neighbour ids attached to every OutlierHit.
NEAREST_NEIGHBOURS = 3
#: Consistency constant of the median absolute deviation: 0.6745 is
#: the 75th percentile of the standard normal distribution.
_MAD_SCALE = 0.6744897501960817
#: A kNN agreement is only meaningful with at least this many peers.
_KNN_MIN_NEIGHBOURS = 3
#: Agreement below this value counts as a label disagreement.
_KNN_AGREE_THRESHOLD = 0.6
#: Minimal robust z of the intra class percentile flag.
_TOP_PCT_Z = 2.0
#: Robust z that already saturates the priority score.
_Z_PRIORITY_SCALE = 6.0


def _prepare(
    samples: Sequence[SampleSpec], matrix: np.ndarray
) -> np.ndarray:
    """Validate the matrix/sample alignment and return a float32 copy."""

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or int(array.shape[0]) != len(samples):
        raise ValueError("feature matrix rows must match samples")
    return array


def _class_groups(
    samples: Sequence[SampleSpec], options: AnalysisOptions
) -> Tuple[Dict[str, int], Dict[str, List[int]]]:
    """Return (all label counts, eligible label -> row indices).

    Eligible classes have at least options.min_class_samples members;
    the counts mapping covers every label and is sorted by name.
    """

    grouped: Dict[str, List[int]] = {}
    for index, sample in enumerate(samples):
        grouped.setdefault(str(sample.label), []).append(int(index))
    ordered = dict(sorted(grouped.items()))
    counts = {label: len(nodes) for label, nodes in ordered.items()}
    eligible = {
        label: nodes
        for label, nodes in ordered.items()
        if len(nodes) >= int(options.min_class_samples)
    }
    return counts, eligible


def _centroid(unit_rows: np.ndarray) -> np.ndarray:
    """Return the normalized mean direction of already unit rows."""

    centroid = np.asarray(unit_rows, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-12:
        return np.zeros(centroid.shape, dtype=np.float64)
    return centroid / norm


def _unit_float64(rows: np.ndarray) -> np.ndarray:
    """Return the rows normalized in float64 for stable statistics.

    The stored embeddings are float32.  The class statistics amplify
    tiny differences through the MAD division, so the math is done in
    float64 to keep the diagnostics reproducible across platforms.
    """

    array = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return array / safe


def _distances_and_z(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (cosine distances to centroid, robust MAD z scores)."""

    unit = _unit_float64(rows)
    centroid = _centroid(unit)
    distances = 1.0 - unit @ centroid
    median = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median)))
    if mad > 0.0:
        z_values = _MAD_SCALE * (distances - median) / mad
    else:
        deviation = float(distances.std())
        if deviation > 0.0:
            z_values = (distances - distances.mean()) / deviation
        else:
            z_values = np.zeros(distances.shape, dtype=np.float64)
    return distances, z_values


def class_stats(
    samples: Sequence[SampleSpec],
    matrix: np.ndarray,
    options: AnalysisOptions,
) -> Tuple[List[ClassStat], Dict[str, int]]:
    """Return the per class distance statistics of one scope.

    Only classes with at least options.min_class_samples members get a
    ClassStat entry; the second element always contains the sample
    count of every label so the caller can report skipped classes.

    Args:
        samples: Samples of one scope, in matrix row order.
        matrix: (n, dim) normalized feature matrix.
        options: Analysis options (min_class_samples).

    Returns:
        A pair (class statistics sorted by label, label to count map).
    """

    array = _prepare(samples, matrix)
    counts, eligible = _class_groups(samples, options)
    statistics: List[ClassStat] = []
    for label in sorted(eligible):
        nodes = eligible[label]
        distances, _ = _distances_and_z(array[nodes])
        quantiles = np.percentile(distances, [50.0, 90.0, 99.0])
        statistics.append(
            ClassStat(
                label=label,
                count=len(nodes),
                mean_dist=round(float(distances.mean()), 6),
                distance_quantiles={
                    "p50": round(float(quantiles[0]), 6),
                    "p90": round(float(quantiles[1]), 6),
                    "p99": round(float(quantiles[2]), 6),
                },
            )
        )
    return statistics, counts


def sample_centroid_stats(
    samples: Sequence[SampleSpec],
    matrix: np.ndarray,
    options: AnalysisOptions,
) -> Dict[str, Tuple[float, float]]:
    """Return (cosine distance, robust z) for every eligible sample.

    Classes below options.min_class_samples are skipped because their
    own centroid is not statistically meaningful.

    Args:
        samples: Samples of one scope, in matrix row order.
        matrix: (n, dim) normalized feature matrix.
        options: Analysis options (min_class_samples).

    Returns:
        A mapping sample_id to (centroid distance, robust z score).
    """

    array = _prepare(samples, matrix)
    _, eligible = _class_groups(samples, options)
    result: Dict[str, Tuple[float, float]] = {}
    for label in sorted(eligible):
        nodes = eligible[label]
        distances, z_values = _distances_and_z(array[nodes])
        for position, node in enumerate(nodes):
            sample_id = str(samples[node].sample_id)
            result[sample_id] = (
                float(distances[position]),
                float(z_values[position]),
            )
    return result


def _agreement_rows(
    samples: Sequence[SampleSpec],
    indices: np.ndarray,
    neighbours: int,
) -> List[Tuple[float, str]]:
    """Return (agreement, majority label) for every matrix row.

    Only the leading neighbours columns of the index block are read, so
    a caller that computed a bigger kNN block can still reproduce the
    historical agreement exactly (the block is ordered by similarity
    descending).  An agreement of -1.0 means the signal was not
    evaluated because less than three neighbours are used.

    Args:
        samples: Samples of one scope, in matrix row order.
        indices: (n, k) neighbour indices, similarity descending.
        neighbours: Amount of columns used for agreement and majority.

    Returns:
        One (agreement, majority label) pair per sample, in row order.
    """

    count = len(samples)
    used = min(int(neighbours), int(indices.shape[1]))
    if used <= 0:
        return [(-1.0, "") for _ in range(count)]
    labels = [str(sample.label) for sample in samples]
    rows: List[Tuple[float, str]] = []
    for row in range(count):
        counted = Counter(
            labels[int(indices[row, column])]
            for column in range(used)
        )
        majority = sorted(
            counted.items(), key=lambda item: (-item[1], item[0])
        )[0][0]
        if used >= _KNN_MIN_NEIGHBOURS:
            agreement = counted.get(labels[row], 0) / float(used)
        else:
            agreement = -1.0
        rows.append((float(agreement), str(majority)))
    return rows


def _nearest_lists(
    samples: Sequence[SampleSpec],
    indices: np.ndarray,
    sims: np.ndarray,
    limit: int,
) -> Tuple[List[Tuple[str, ...]], List[Tuple[float, ...]]]:
    """Return the nearest sample ids and similarities of every row.

    The kNN block is ordered by similarity descending, so its leading
    columns are exactly the nearest neighbours.  The row itself is
    skipped defensively and at most limit neighbours are kept.

    Args:
        samples: Samples of one scope, in matrix row order.
        indices: (n, k) neighbour indices.
        sims: (n, k) neighbour cosine similarities.
        limit: Maximal amount of neighbours per sample.

    Returns:
        A pair (nearest ids, rounded similarities) of two aligned
        lists, one tuple per sample.
    """

    ids: List[Tuple[str, ...]] = []
    values: List[Tuple[float, ...]] = []
    for row in range(len(samples)):
        row_ids: List[str] = []
        row_sims: List[float] = []
        for column in range(int(indices.shape[1])):
            other = int(indices[row, column])
            if other == row:
                continue
            row_ids.append(str(samples[other].sample_id))
            row_sims.append(round(float(sims[row, column]), 4))
            if len(row_ids) >= int(limit):
                break
        ids.append(tuple(row_ids))
        values.append(tuple(row_sims))
    return ids, values


def knn_label_consistency(
    samples: Sequence[SampleSpec],
    matrix: np.ndarray,
    options: AnalysisOptions,
) -> Dict[str, Tuple[float, str]]:
    """Return (label agreement, majority neighbour label) per sample.

    The k nearest neighbours are taken over the whole scope (not per
    class), so a sample surrounded by another class gets a low
    agreement.  An agreement of -1.0 means the kNN signal was not
    evaluated because less than three neighbours are available.

    Args:
        samples: Samples of one scope, in matrix row order.
        matrix: (n, dim) normalized feature matrix.
        options: Analysis options (knn_k).

    Returns:
        A mapping sample_id to (agreement in [0, 1] or -1, majority
        neighbour label).
    """

    array = _prepare(samples, matrix)
    count = len(samples)
    result: Dict[str, Tuple[float, str]] = {}
    if count < 2:
        return result
    neighbours = min(int(options.knn_k), count - 1)
    if neighbours <= 0:
        return result
    indices, _ = vectors.cosine_knn(array, neighbours)
    rows = _agreement_rows(samples, indices, neighbours)
    for row, (agreement, majority) in enumerate(rows):
        result[str(samples[row].sample_id)] = (agreement, majority)
    return result


def _expected_flags(
    rank: int,
    top_count: int,
    distance_z: float,
    agreement: float,
    options: AnalysisOptions,
) -> List[str]:
    """Return the flags of one sample according to the documented rules."""

    flags: List[str] = []
    if distance_z >= float(options.outlier_z):
        flags.append("centroid_outlier")
    if (
        top_count > 0
        and rank < top_count
        and distance_z >= _TOP_PCT_Z
    ):
        flags.append("outlier_top_pct")
    if 0.0 <= agreement < _KNN_AGREE_THRESHOLD:
        flags.append("knn_disagree")
    if "centroid_outlier" in flags and "knn_disagree" in flags:
        flags.append("mislabel_suspect")
    return flags


def find_outliers(
    samples: Sequence[SampleSpec],
    matrix: np.ndarray,
    options: AnalysisOptions,
) -> List[OutlierHit]:
    """Return the flagged samples of one scope, by priority descending.

    Rules (all thresholds come from the analysis options):

    * centroid_outlier: robust z of the intra class centroid distance
      reaches outlier_z;
    * outlier_top_pct: the sample is among the outlier_pct farthest
      samples of its class and its robust z is at least 2.0;
    * knn_disagree: the label agreement with the k nearest neighbours
      is below 0.6 (needs at least three neighbours);
    * mislabel_suspect: centroid_outlier and knn_disagree together.

    The priority is 0.5 * min(z / 6, 1) + 0.5 * (1 - agreement); a
    sample without a usable kNN signal contributes only the z term.

    Args:
        samples: Samples of one scope, in matrix row order.
        matrix: (n, dim) normalized feature matrix.
        options: Analysis options (min_class_samples, outlier_z,
            outlier_pct, knn_k).

    Returns:
        The OutlierHit list (empty when less than five samples are
        given or no sample is flagged).  Every hit carries the ids of
        its NEAREST_NEIGHBOURS closest samples and their cosine
        similarity, and the whole stage calls cosine_knn only once.
    """

    count = len(samples)
    if count < 5:
        return []
    array = _prepare(samples, matrix)
    _, eligible = _class_groups(samples, options)
    if not eligible:
        return []
    centroid_stats = sample_centroid_stats(samples, array, options)
    neighbours = min(
        max(int(options.knn_k), NEAREST_NEIGHBOURS), count - 1
    )
    indices, sims = vectors.cosine_knn(array, neighbours)
    agreement_neighbours = min(int(options.knn_k), count - 1)
    consistency = _agreement_rows(
        samples, indices, agreement_neighbours
    )
    nearest_ids, nearest_similarities = _nearest_lists(
        samples, indices, sims, NEAREST_NEIGHBOURS
    )
    hits: List[Tuple[int, OutlierHit]] = []
    percentile = float(options.outlier_pct)
    for label in sorted(eligible):
        nodes = eligible[label]
        distances = np.asarray(
            [
                centroid_stats[str(samples[node].sample_id)][0]
                for node in nodes
            ],
            dtype=np.float64,
        )
        z_values = np.asarray(
            [
                centroid_stats[str(samples[node].sample_id)][1]
                for node in nodes
            ],
            dtype=np.float64,
        )
        ranking = np.argsort(-distances, kind="stable")
        rank_of = np.empty(len(nodes), dtype=np.int64)
        rank_of[ranking] = np.arange(len(nodes))
        top_count = 0
        if percentile > 0.0:
            top_count = max(1, int(np.ceil(percentile * len(nodes))))
        for position, node in enumerate(nodes):
            sample_id = str(samples[node].sample_id)
            agreement, majority = consistency[int(node)]
            flags = _expected_flags(
                int(rank_of[position]),
                top_count,
                float(z_values[position]),
                float(agreement),
                options,
            )
            if not flags:
                continue
            z_term = min(
                max(float(z_values[position]), 0.0) / _Z_PRIORITY_SCALE,
                1.0,
            )
            agreement_term = (
                1.0 - float(agreement) if agreement >= 0.0 else 0.0
            )
            priority = 0.5 * z_term + 0.5 * agreement_term
            hits.append(
                (
                    int(node),
                    OutlierHit(
                        sample_id=sample_id,
                        label=str(samples[node].label),
                        centroid_dist=round(
                            float(distances[position]), 6
                        ),
                        robust_z=round(float(z_values[position]), 6),
                        knn_agreement=round(float(agreement), 6),
                        knn_majority_label=str(majority),
                        flags=tuple(flags),
                        priority=round(float(priority), 6),
                        nearest=nearest_ids[int(node)],
                        nearest_sims=nearest_similarities[int(node)],
                    ),
                )
            )
    hits.sort(key=lambda item: (-item[1].priority, item[0]))
    return [hit for _, hit in hits]
