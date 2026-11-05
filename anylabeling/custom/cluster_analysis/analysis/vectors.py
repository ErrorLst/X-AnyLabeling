"""Vector helpers: normalization, chunked kNN, PCA and silhouette.

The embedding matrices are stored as L2 normalized float32 rows, which
makes the dot product equal to the cosine similarity.  Everything here
is pure numpy: no Qt, no onnxruntime and no file access, so the module
can be reused by the headless pipeline and by the reporting layer.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "cosine_knn",
    "encode_labels",
    "entropy_from_counts",
    "l2_normalize",
    "pca_project",
    "pca_whiten",
    "silhouette_score",
]

#: A row whose norm is below this threshold counts as a zero vector and
#: is kept at zero instead of being divided by an epsilon.
_EPS = 1e-12
#: Upper bound of the temporary similarity block (float32, ~32 MB).
_BLOCK_ELEMENTS = 8_000_000
#: Silhouette is computed on at most this many sampled points.
_SILHOUETTE_MAX = 2000

#: Accepted sources of randomness: None, an integer seed or a generator.
RngLike = Optional[Union[int, np.random.Generator]]


def l2_normalize(matrix: np.ndarray, axis: int = 1) -> np.ndarray:
    """Return the row wise L2 normalized copy of a matrix.

    Zero vectors are protected: instead of dividing by an epsilon they
    stay zero, so a degenerate embedding never produces NaN/inf.

    Args:
        matrix: The input array, usually (n_samples, dim).
        axis: The axis along which the norm is computed.

    Returns:
        A float32 array with the same shape as the input matrix.
    """

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 0:
        raise ValueError("matrix must have at least one dimension")
    norms = np.linalg.norm(array, axis=axis, keepdims=True)
    safe = np.where(norms > _EPS, norms, np.float32(1.0))
    return (array / safe).astype(np.float32, copy=False)


def _as_rng(rng: RngLike) -> np.random.Generator:
    """Return a numpy generator for None/int/Generator input."""

    if rng is None:
        return np.random.default_rng(0)
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    return rng


def cosine_knn(
    matrix: np.ndarray,
    k: int,
    chunk_size: int = 2048,
    exclude_self: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the top-k cosine neighbours of every row.

    Rows are normalized again defensively, so both a normalized and a
    raw feature matrix can be passed in.  The similarity blocks are
    computed chunk by chunk, which bounds the peak memory even for large
    datasets; chunk_size is an upper bound of the row chunk and is
    reduced automatically when the matrix is wide.

    Args:
        matrix: (n, dim) feature matrix.
        k: Number of neighbours per row.  Values above n - 1 (with
            exclude_self) or above n are clamped.
        chunk_size: Preferred amount of rows per similarity block.
        exclude_self: When True the row itself is masked with -inf and
            therefore never returned.

    Returns:
        A tuple (indices, sims) of int32 (n, k) and float32 (n, k)
        arrays ordered by similarity descending; ties are broken by the
        row index ascending so the output is stable.
    """

    vectors = l2_normalize(matrix)
    if vectors.ndim != 2:
        raise ValueError("matrix must be 2-D")
    count = int(vectors.shape[0])
    wanted = max(0, int(k))
    wanted = min(wanted, count - 1 if exclude_self else count)
    if count == 0 or wanted <= 0:
        return (
            np.zeros((count, 0), dtype=np.int32),
            np.zeros((count, 0), dtype=np.float32),
        )

    rows_per_block = max(
        1, min(int(chunk_size), _BLOCK_ELEMENTS // max(count, 1))
    )
    indices = np.empty((count, wanted), dtype=np.int32)
    sims = np.empty((count, wanted), dtype=np.float32)
    for start in range(0, count, rows_per_block):
        stop = min(start + rows_per_block, count)
        block = vectors[start:stop] @ vectors.T
        if exclude_self:
            local = np.arange(stop - start)
            block[local, np.arange(start, stop)] = -np.inf
        partial = np.argpartition(-block, wanted - 1, axis=1)
        partial = partial[:, :wanted]
        partial_sims = np.take_along_axis(block, partial, axis=1)
        order = np.lexsort((partial, -partial_sims), axis=1)
        indices[start:stop] = np.take_along_axis(
            partial, order, axis=1
        ).astype(np.int32)
        sims[start:stop] = np.take_along_axis(
            partial_sims, order, axis=1
        ).astype(np.float32)
    return indices, sims


def pca_whiten(matrix: np.ndarray, dim: int) -> np.ndarray:
    """Return the centered and whitened SVD/PCA projection.

    The number of kept components is min(dim, D, n - 1): a whitening
    direction with zero variance must never be divided by zero.  The
    output columns have unit sample variance.

    Args:
        matrix: (n, D) input matrix.
        dim: Requested number of components.

    Returns:
        A float32 (n, keep) array; for n <= 1 or dim <= 0 a plain copy
        of the input is returned.
    """

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("matrix must be 2-D")
    count, width = int(array.shape[0]), int(array.shape[1])
    if count <= 1 or int(dim) <= 0:
        return array.copy()
    keep = min(int(dim), width, count - 1)
    if keep <= 0:
        return array.copy()

    mean = array.mean(axis=0, keepdims=True)
    centered = (array - mean).astype(np.float32)
    _, singular, components = np.linalg.svd(centered, full_matrices=False)
    scales = singular[:keep] / np.sqrt(float(max(count - 1, 1)))
    scales = np.maximum(scales, np.float32(_EPS))
    projected = centered @ components[:keep].T
    return (projected / scales).astype(np.float32, copy=False)


def pca_project(matrix: np.ndarray, dim: int = 2) -> np.ndarray:
    """Return the centered SVD/PCA projection without whitening.

    Args:
        matrix: (n, D) input matrix.
        dim: Requested number of components.

    Returns:
        A float32 (n, min(dim, D)) array.  When the data has less than
        min(dim, D) effective dimensions (less than three samples, for
        instance) the missing trailing columns are zero, so the scatter
        consumer can always unpack two coordinates.
    """

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("matrix must be 2-D")
    count, width = int(array.shape[0]), int(array.shape[1])
    limit = max(0, min(int(dim), width))
    if count <= 1 or limit == 0:
        return np.zeros((count, limit), dtype=np.float32)

    mean = array.mean(axis=0, keepdims=True)
    centered = (array - mean).astype(np.float32)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    keep = min(limit, count - 1)
    projected = np.zeros((count, limit), dtype=np.float32)
    projected[:, :keep] = (centered @ components[:keep].T).astype(
        np.float32
    )
    return projected


def _euclidean_block(block: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Return the Euclidean distances between two row blocks."""

    left = np.asarray(block, dtype=np.float64)
    right = np.asarray(matrix, dtype=np.float64)
    left_sq = np.einsum("ij,ij->i", left, left)[:, None]
    right_sq = np.einsum("ij,ij->i", right, right)[None, :]
    squared = left_sq + right_sq - 2.0 * (left @ right.T)
    return np.sqrt(np.maximum(squared, 0.0))


def _distance_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return the full Euclidean distance matrix, block by block."""

    count = int(matrix.shape[0])
    chunk = max(1, min(count, _BLOCK_ELEMENTS // max(count, 1)))
    distances = np.empty((count, count), dtype=np.float64)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        distances[start:stop] = _euclidean_block(
            matrix[start:stop], matrix
        )
    return distances


def silhouette_score(
    vectors: np.ndarray,
    labels: Sequence,
    sample_size: int = _SILHOUETTE_MAX,
    rng: RngLike = None,
) -> float:
    """Return the mean Euclidean silhouette of the given labels.

    At most sample_size points are sampled with rng; the distances are
    computed in blocks so the peak memory stays bounded.  Singleton
    clusters contribute nothing, and a result with less than two non
    empty clusters is reported as -1.0 (not computable).

    Args:
        vectors: (n, dim) feature matrix.
        labels: One label per row.
        sample_size: Maximum amount of points used by the estimate.
        rng: None, an integer seed or a numpy.random.Generator.

    Returns:
        The mean silhouette in [-1, 1], or -1.0 when the score cannot
        be computed (less than two points or one cluster only).
    """

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        return -1.0
    label_array = np.asarray(labels)
    count = int(matrix.shape[0])
    if count < 2 or label_array.shape[0] != count:
        return -1.0
    if np.unique(label_array).size < 2:
        return -1.0

    limit = int(sample_size) if int(sample_size) > 0 else count
    limit = max(2, min(limit, _SILHOUETTE_MAX if limit > 2 else 2))
    generator = _as_rng(rng)
    if count > limit:
        picked = generator.choice(count, size=limit, replace=False)
        picked = np.sort(picked)
        work = matrix[picked]
        work_labels = label_array[picked]
    else:
        work = matrix
        work_labels = label_array
    total = int(work.shape[0])
    if np.unique(work_labels).size < 2:
        return -1.0

    distances = _distance_matrix(work)
    _, inverse = np.unique(work_labels, return_inverse=True)
    sizes = np.bincount(inverse, minlength=int(inverse.max()) + 1)
    clusters = int(sizes.size)
    sums = np.zeros((clusters, total), dtype=np.float64)
    for code in range(clusters):
        sums[code] = distances[inverse == code].sum(axis=0)
    means = sums / np.maximum(sizes, 1)[:, None]

    rows = np.arange(total)
    has_peer = sizes[inverse] > 1
    within = np.zeros(total, dtype=np.float64)
    within[has_peer] = (
        sums[inverse[has_peer], rows[has_peer]]
        / (sizes[inverse[has_peer]] - 1)
    )
    order = np.argsort(means, axis=0, kind="stable")
    best = order[0]
    second = order[1]
    nearest = np.where(
        best == inverse, means[second, rows], means[best, rows]
    )
    denominator = np.maximum(within, nearest)
    usable = has_peer & (denominator > 0.0)
    if not np.any(usable):
        return 0.0 if np.any(has_peer) else -1.0
    values = (nearest[usable] - within[usable]) / denominator[usable]
    return float(values.mean())


def encode_labels(labels: Sequence) -> Tuple[np.ndarray, List[str]]:
    """Encode arbitrary labels as dense integer codes.

    Args:
        labels: One hashable label per sample.

    Returns:
        A pair (codes, names) where names is the sorted list of unique
        labels and codes is an int32 array with the position of every
        label inside names.
    """

    text = [str(item) for item in labels]
    names = sorted(set(text))
    positions = {name: index for index, name in enumerate(names)}
    codes = np.fromiter(
        (positions[item] for item in text),
        dtype=np.int32,
        count=len(text),
    )
    return codes, names


def entropy_from_counts(counts: Sequence[float]) -> float:
    """Return the normalized Shannon entropy of a count vector.

    The value is normalized to [0, 1] by the entropy of a uniform
    distribution over the non empty categories: one category (or an
    empty vector) yields 0.0 and a perfectly balanced vector yields 1.0.

    Args:
        counts: Non negative counts per category.

    Returns:
        The normalized entropy in [0, 1].
    """

    values = np.asarray(list(counts), dtype=np.float64)
    if values.size == 0:
        return 0.0
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    positive = values[values > 0.0] / total
    if positive.size <= 1:
        return 0.0
    entropy = float(-(positive * np.log(positive)).sum())
    normalized = entropy / float(np.log(positive.size))
    return float(min(max(normalized, 0.0), 1.0))
