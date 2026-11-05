"""Duplicate and near duplicate detection on normalized features.

Two kinds of edges are collected:

* embedding edges: kNN cosine edges that reach the duplicate threshold
  (chaining is therefore included);
* exact-file edges: samples whose source image has the same sha256
  digest as another sample (independent of the embedding).

The sample edges are then re-grouped by image: all groups that share one
source image (a picture with several annotated targets contributes
several samples) are merged, so one image never shows up in two
duplicate groups.  Groups that cover only one image after the merge (a
picture with two near identical annotations) are not reported: a
duplicate group means two or more duplicate pictures.  The member lists
keep every sample of those pictures so reports stay fully traceable,
while the result page folds them to one card per picture.

Groups are numbered by picture count descending (then by member count),
and the whole module is deterministic given the same input.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import AnalysisOptions
from ..types import DuplicateGroup, SampleSpec
from . import vectors

__all__ = ["DEFAULT_THRESHOLDS", "find_duplicates", "threshold_preview"]

#: Preview thresholds shown by the configuration page.
DEFAULT_THRESHOLDS = (0.90, 0.93, 0.95, 0.97, 0.99)

#: Minimal amount of pictures of a reported duplicate group.
_MIN_GROUP_SIZE = 2


class _UnionFind:
    """Tiny disjoint set helper with path compression."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(int(size)))
        self._rank = [0] * int(size)

    def find(self, node: int) -> int:
        """Return the representative of a node."""

        root = int(node)
        while self._parent[root] != root:
            self._parent[root] = self._parent[self._parent[root]]
            root = self._parent[root]
        return root

    def union(self, left: int, right: int) -> None:
        """Merge the sets of two nodes."""

        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self._rank[left_root] < self._rank[right_root]:
            left_root, right_root = right_root, left_root
        self._parent[right_root] = left_root
        if self._rank[left_root] == self._rank[right_root]:
            self._rank[left_root] += 1


def _knn_pairs(
    indices: np.ndarray,
    sims: np.ndarray,
    threshold: float,
) -> Dict[Tuple[int, int], float]:
    """Return the undirected kNN edges reaching one threshold.

    Args:
        indices: (n, k) neighbour indices.
        sims: (n, k) neighbour similarities.
        threshold: Minimal similarity of a kept edge.

    Returns:
        A mapping (smaller_index, larger_index) to the similarity.
    """

    pairs: Dict[Tuple[int, int], float] = {}
    rows = int(indices.shape[0])
    slots = int(indices.shape[1])
    for row in range(rows):
        for slot in range(slots):
            other = int(indices[row, slot])
            if other == row:
                continue
            similarity = float(sims[row, slot])
            if similarity < float(threshold):
                continue
            key = (row, other) if row < other else (other, row)
            current = pairs.get(key)
            if current is None or similarity > current:
                pairs[key] = similarity
    return pairs


def _components(
    count: int, pairs: Mapping[Tuple[int, int], float]
) -> Dict[int, List[int]]:
    """Return the connected components of the kept kNN edges."""

    union = _UnionFind(count)
    for left, right in sorted(pairs):
        union.union(left, right)
    members: Dict[int, List[int]] = {}
    for node in range(count):
        members.setdefault(union.find(node), []).append(node)
    return members


def _bbox_area(sample: SampleSpec) -> float:
    """Return the bbox area of one sample."""

    bbox = sample.bbox or (0.0, 0.0, 0.0, 0.0)
    width = max(float(bbox[2]) - float(bbox[0]), 0.0)
    height = max(float(bbox[3]) - float(bbox[1]), 0.0)
    return width * height


def _label_counts(
    samples: Sequence[SampleSpec], nodes: Sequence[int]
) -> Dict[str, int]:
    """Return the label counts of a group, ordered by count descending."""

    counter = Counter(str(samples[int(node)].label) for node in nodes)
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return {label: int(count) for label, count in ordered}


def _representative(
    samples: Sequence[SampleSpec],
    unit: Optional[np.ndarray],
    nodes: Sequence[int],
) -> str:
    """Return the member with the best average within group similarity.

    Ties are broken by the larger bbox area and then by the smaller
    sample index, so the choice never depends on the traversal order.
    Without a unit matrix the first node is used.
    """

    ordered = sorted(int(node) for node in nodes)
    if len(ordered) == 1 or unit is None:
        return str(samples[ordered[0]].sample_id)
    block = unit[ordered]
    similarity = block @ block.T
    count = len(ordered)
    average = (similarity.sum(axis=1) - 1.0) / float(count - 1)
    best_key: Optional[Tuple[float, float, int]] = None
    best_node = ordered[0]
    for position, node in enumerate(ordered):
        key = (
            float(average[position]),
            _bbox_area(samples[node]),
            -node,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_node = node
    return str(samples[best_node].sample_id)


def _image_key(sample: SampleSpec) -> str:
    """Return the picture identity of one sample."""

    relpath = str(getattr(sample, "image_relpath", "") or "")
    if relpath:
        return relpath
    image_path = str(getattr(sample, "image_path", "") or "")
    if image_path:
        return image_path
    return str(getattr(sample, "sample_id", ""))


def _image_keys(
    samples: Sequence[SampleSpec], nodes: Sequence[int]
) -> Set[str]:
    """Return the picture keys of one sample node list."""

    return {_image_key(samples[int(node)]) for node in nodes}


def _embedding_payloads(
    samples: Sequence[SampleSpec],
    indices: np.ndarray,
    sims: np.ndarray,
    threshold: float,
) -> List[Dict]:
    """Return one edge payload per embedding component of two samples."""

    pairs = _knn_pairs(indices, sims, threshold)
    if not pairs:
        return []
    components = _components(len(samples), pairs)
    payloads: List[Dict] = []
    for nodes in components.values():
        if len(nodes) < _MIN_GROUP_SIZE:
            continue
        ordered = sorted(int(node) for node in nodes)
        member_set = set(ordered)
        edge_sims = [
            similarity
            for (left, right), similarity in pairs.items()
            if left in member_set and right in member_set
        ]
        payloads.append(
            {
                "nodes": ordered,
                "kind": "embedding",
                "min_sim": float(min(edge_sims)) if edge_sims else 1.0,
                "max_sim": float(max(edge_sims)) if edge_sims else 1.0,
            }
        )
    return payloads


def _exact_payloads(
    samples: Sequence[SampleSpec],
    image_sha1_by_relpath: Mapping[str, str],
) -> List[Dict]:
    """Return one edge payload per bucket of identical source files."""

    buckets: Dict[str, List[int]] = {}
    for index, sample in enumerate(samples):
        digest = image_sha1_by_relpath.get(str(sample.image_relpath))
        if not digest:
            continue
        buckets.setdefault(str(digest), []).append(index)
    payloads: List[Dict] = []
    for nodes in buckets.values():
        if len(nodes) < _MIN_GROUP_SIZE:
            continue
        payloads.append(
            {
                "nodes": sorted(int(node) for node in nodes),
                "kind": "exact-file",
                "min_sim": 1.0,
                "max_sim": 1.0,
            }
        )
    payloads.sort(
        key=lambda item: (
            -len(item["nodes"]),
            str(samples[item["nodes"][0]].image_relpath),
            item["nodes"][0],
        )
    )
    return payloads


def _merge_payloads_by_image(
    samples: Sequence[SampleSpec], payloads: Sequence[Dict]
) -> List[Dict]:
    """Merge payloads sharing one picture and drop one picture groups."""

    if not payloads:
        return []
    parent = _UnionFind(len(payloads))
    owner: Dict[str, int] = {}
    for index, payload in enumerate(payloads):
        for node in payload["nodes"]:
            key = _image_key(samples[int(node)])
            first = owner.get(key)
            if first is None:
                owner[key] = index
            else:
                parent.union(first, index)
    grouped: Dict[int, List[Dict]] = {}
    for index, payload in enumerate(payloads):
        grouped.setdefault(parent.find(index), []).append(payload)
    merged: List[Dict] = []
    for group in grouped.values():
        nodes = sorted(
            {int(node) for payload in group for node in payload["nodes"]}
        )
        image_count = len(_image_keys(samples, nodes))
        if image_count < _MIN_GROUP_SIZE:
            continue
        kinds = {str(payload["kind"]) for payload in group}
        merged.append(
            {
                "nodes": nodes,
                "kind": (
                    "exact-file"
                    if kinds == {"exact-file"}
                    else "embedding"
                ),
                "min_sim": min(
                    float(payload["min_sim"]) for payload in group
                ),
                "max_sim": max(
                    float(payload["max_sim"]) for payload in group
                ),
                "image_count": image_count,
            }
        )
    merged.sort(
        key=lambda item: (
            -int(item["image_count"]),
            -len(item["nodes"]),
            item["nodes"][0],
        )
    )
    return merged


def _build_groups(
    samples: Sequence[SampleSpec],
    unit: Optional[np.ndarray],
    payloads: Sequence[Dict],
) -> List[DuplicateGroup]:
    """Build the frozen DuplicateGroup list of the merged payloads."""

    groups: List[DuplicateGroup] = []
    for group_id, payload in enumerate(payloads):
        nodes = list(payload["nodes"])
        labels = _label_counts(samples, nodes)
        groups.append(
            DuplicateGroup(
                group_id=int(group_id),
                scope=str(samples[nodes[0]].scope),
                kind=str(payload["kind"]),
                members=tuple(
                    str(samples[node].sample_id) for node in nodes
                ),
                min_sim=round(float(payload["min_sim"]), 6),
                max_sim=round(float(payload["max_sim"]), 6),
                labels=labels,
                cross_class=len(labels) > 1,
                representative=_representative(samples, unit, nodes),
            )
        )
    return groups


def find_duplicates(
    samples: Sequence[SampleSpec],
    matrix: np.ndarray,
    options: AnalysisOptions,
    image_sha1_by_relpath: Optional[Mapping[str, str]] = None,
) -> List[DuplicateGroup]:
    """Return the duplicate groups of one analysis scope.

    Embedding groups are connected components of the kNN graph whose
    edges reach options.dup_threshold: a chain of near duplicates is one
    group even when its two ends are below the threshold.  When the
    digest mapping is given, exact-file edges are added for identical
    source files (the pipeline passes it for the background scope only).

    All groups sharing one source image are merged afterwards, therefore
    one picture is part of at most one group.  Groups that do not cover
    at least two pictures are dropped: a duplicate group always means at
    least two duplicate pictures.

    Args:
        samples: Samples of one scope, in matrix row order.
        matrix: (n, dim) normalized feature matrix.
        options: Analysis options (dup_threshold, knn_k).
        image_sha1_by_relpath: Optional image relpath to digest map.

    Returns:
        Groups with at least two pictures, numbered by picture count
        descending; an empty list when there are less than two samples
        or no duplicate at all.
    """

    count = len(samples)
    if count < _MIN_GROUP_SIZE:
        return []
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or int(array.shape[0]) != count:
        raise ValueError("feature matrix rows must match samples")
    payloads: List[Dict] = []
    unit: Optional[np.ndarray] = None
    neighbours = min(int(options.knn_k), count - 1)
    if neighbours > 0:
        indices, sims = vectors.cosine_knn(array, neighbours)
        unit = vectors.l2_normalize(array)
        payloads.extend(
            _embedding_payloads(
                samples, indices, sims, float(options.dup_threshold)
            )
        )
    if image_sha1_by_relpath:
        payloads.extend(
            _exact_payloads(samples, image_sha1_by_relpath)
        )
    if not payloads:
        return []
    merged = _merge_payloads_by_image(samples, payloads)
    return _build_groups(samples, unit, merged)


def threshold_preview(
    matrix: np.ndarray,
    options: AnalysisOptions,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    samples: Optional[Sequence[SampleSpec]] = None,
) -> Dict[float, int]:
    """Return the amount of samples affected by each duplicate threshold.

    Measurement contract: the kNN graph is computed once with
    k = min(options.knn_k, n - 1) and reused for every threshold; for a
    threshold t a sample counts as affected when it belongs to a
    connected component of at least two samples whose edges all reach
    t.  When samples are given, components that cover only one picture
    are ignored, exactly like find_duplicates drops them after its
    image level merge.

    Args:
        matrix: (n, dim) normalized feature matrix.
        options: Analysis options (knn_k).
        thresholds: Cosine thresholds to preview.
        samples: Optional samples aligned with the matrix rows; without
            it every component of two samples is counted.

    Returns:
        A mapping threshold to the amount of affected samples.
    """

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("matrix must be 2-D")
    values = sorted({float(item) for item in thresholds})
    count = int(array.shape[0])
    if count < _MIN_GROUP_SIZE:
        return {value: 0 for value in values}
    neighbours = min(int(options.knn_k), count - 1)
    if neighbours <= 0:
        return {value: 0 for value in values}
    indices, sims = vectors.cosine_knn(array, neighbours)
    preview: Dict[float, int] = {}
    for value in values:
        pairs = _knn_pairs(indices, sims, value)
        components = _components(count, pairs)
        affected = 0
        for nodes in components.values():
            if len(nodes) < _MIN_GROUP_SIZE:
                continue
            if samples is not None and len(
                _image_keys(samples, nodes)
            ) < _MIN_GROUP_SIZE:
                continue
            affected += len(nodes)
        preview[value] = int(affected)
    return preview
