"""Target level duplicate detection on DINOv2 features."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from . import config
from .types import DedupGroup, FpSample


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(int(size)))
        self.rank = [0] * int(size)

    def find(self, node: int) -> int:
        root = int(node)
        while self.parent[root] != root:
            self.parent[root] = self.parent[self.parent[root]]
            root = self.parent[root]
        return root

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def build_groups(
    samples: Sequence[FpSample],
    threshold: float = config.DEDUP_THRESHOLD,
    knn: int = config.DEDUP_KNN,
    same_class: bool = True,
) -> List[DedupGroup]:
    """Group near-duplicate false-positive targets."""

    import numpy as np

    from anylabeling.custom.cluster_analysis.analysis import vectors

    samples = list(samples)
    if not samples:
        return []
    indexed = [item for item in samples if item.vector is not None]
    if not indexed:
        return [
            DedupGroup(
                group_id=index,
                label=item.label,
                members=[item.pred_id],
                representative=item.pred_id,
                relpath=item.relpath,
            )
            for index, item in enumerate(samples)
        ]
    matrix = np.stack([np.asarray(item.vector, dtype=np.float32) for item in indexed])
    unit = vectors.l2_normalize(matrix)
    count = len(indexed)
    neighbours = max(0, min(int(knn), count - 1))
    pairs = []
    if neighbours > 0:
        indices, sims = vectors.cosine_knn(unit, neighbours)
        for row in range(count):
            for slot in range(neighbours):
                other = int(indices[row, slot])
                if other == row:
                    continue
                similarity = float(sims[row, slot])
                if similarity < float(threshold):
                    continue
                if same_class and indexed[row].label != indexed[other].label:
                    continue
                pairs.append((row, other, similarity))
    union = _UnionFind(count)
    for left, right, _similarity in pairs:
        union.union(left, right)
    members: Dict[int, List[int]] = {}
    for index in range(count):
        members.setdefault(union.find(index), []).append(index)
    # Samples without a vector are unique groups.
    groups: List[DedupGroup] = []
    group_id = 1
    for root in sorted(members, key=lambda item: min(members[item])):
        nodes = sorted(members[root])
        block = unit[nodes]
        similarity = block @ block.T
        if len(nodes) == 1:
            best = nodes[0]
            best_sim = 1.0
        else:
            average = (similarity.sum(axis=1) - 1.0) / float(
                len(nodes) - 1
            )
            best = nodes[int(average.argmax())]
            best_sim = float(average.max())
        representative = indexed[best]
        sub = similarity[np.triu_indices(len(nodes), 1)]
        min_sim = float(sub.min()) if len(sub) else 1.0
        max_sim = float(sub.max()) if len(sub) else 1.0
        groups.append(
            DedupGroup(
                group_id=group_id,
                label=representative.label,
                members=[indexed[node].pred_id for node in nodes],
                representative=representative.pred_id,
                relpath=representative.relpath,
                min_sim=min_sim,
                max_sim=max_sim,
            )
        )
        group_id += 1
    for item in samples:
        if item.vector is not None:
            continue
        groups.append(
            DedupGroup(
                group_id=group_id,
                label=item.label,
                members=[item.pred_id],
                representative=item.pred_id,
                relpath=item.relpath,
            )
        )
        group_id += 1
    return groups


def candidate_images(groups: Sequence[DedupGroup]) -> List[str]:
    return sorted(
        {item.relpath for item in groups},
        key=config.natural_key,
    )
