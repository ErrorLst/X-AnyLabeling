"""Split one cluster analysis run into YOLO train/val data.

The layer is pure stdlib (plus PyYAML at write time) and Qt free.  It
consumes one completed ClusterResult plus the set of images the user
marked as deleted and builds a deterministic, image level train/val
split:

* duplicate groups are assigned as whole units first;
* clusters that still cover at least two images are split next, each
  of them contributing at least one image to both sides;
* single image clusters and unclustered images are placed last, after
  the ratio target has been satisfied by the larger units; leftovers
  of a pruned duplicate group return to their cluster first.

The final validation share must stay inside the configured lower and
upper bound; an impossible split is refused instead of being written.
The archive is laid out as an Ultralytics detection dataset:

    data.yaml
    class.txt
    images/train/<image_relpath>
    images/val/<image_relpath>
    labels/train/<stem>.txt
    labels/val/<stem>.txt

Labels are derived from the analysed object samples (HBB boxes), so the
split, the duplicate groups and the cluster assignments always speak
about exactly the same samples.  Background images get an empty label
file.  The write goes through a .part file that is renamed only after
the whole archive is complete.
"""

from __future__ import annotations

import datetime
import math
import os
import random
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import types, zip_export

__all__ = [
    "DEFAULT_MAX_RATIO",
    "DEFAULT_MIN_RATIO",
    "DEFAULT_SEED",
    "CLASSES_NAME",
    "DEFAULT_TARGET_RATIO",
    "SplitCancelled",
    "SplitEntry",
    "SplitOptions",
    "SplitPlan",
    "SplitRefused",
    "SplitStats",
    "SplitSummary",
    "build_split_plan",
    "default_split_name",
    "export_split_zip",
    "validate_split_options",
]

#: Progress callback: (done_images, total_images, message).
ProgressFn = Callable[[int, int, str], None]

#: Cancellation callback, checked before every image.
CancelFn = Callable[[], bool]

#: Defaults of the three percentage inputs.
DEFAULT_TARGET_RATIO = 0.20
DEFAULT_MIN_RATIO = 0.10
DEFAULT_MAX_RATIO = 0.30
DEFAULT_SEED = 42

#: Arcnames of the archive.
IMAGES_DIRNAME = "images"
LABELS_DIRNAME = "labels"
TRAIN_DIRNAME = "train"
VAL_DIRNAME = "val"
YAML_NAME = "data.yaml"
CLASSES_NAME = "class.txt"

_LABEL_SUFFIX = ".txt"
_EPSILON = 1e-9
_NL = chr(10)


class SplitError(RuntimeError):
    """Base error of the train/val split export."""


class SplitRefused(SplitError):
    """Raised when the requested split cannot satisfy its own rules."""


class SplitCancelled(SplitError):
    """Raised when the user cancelled the archive write."""


@dataclass(frozen=True)
class SplitOptions:
    """The three ratio inputs plus the shuffle seed."""

    val_ratio: float = DEFAULT_TARGET_RATIO
    min_ratio: float = DEFAULT_MIN_RATIO
    max_ratio: float = DEFAULT_MAX_RATIO
    seed: int = DEFAULT_SEED
    classes_file: str = ""


@dataclass(frozen=True)
class SplitEntry:
    """One image of the split with its preformatted YOLO label rows."""

    image_path: str
    image_relpath: str
    scope: str
    labels: Tuple[str, ...] = ()
    box_count: int = 0


@dataclass(frozen=True)
class SplitStats:
    """Counters shown by the split dialog."""

    total_images: int = 0
    object_images: int = 0
    background_images: int = 0
    marked_images: int = 0
    missing_images: int = 0
    missing_labels: int = 0
    duplicate_groups: int = 0
    duplicate_images: int = 0
    duplicate_train_images: int = 0
    duplicate_val_images: int = 0
    multi_clusters: int = 0
    singleton_clusters: int = 0
    unclustered_images: int = 0
    cluster_images: int = 0
    cluster_train_images: int = 0
    cluster_val_images: int = 0
    deferred_images: int = 0
    deferred_train_images: int = 0
    deferred_val_images: int = 0


@dataclass(frozen=True)
class SplitPlan:
    """Frozen result of one split calculation."""

    options: SplitOptions
    train: Tuple[SplitEntry, ...] = ()
    val: Tuple[SplitEntry, ...] = ()
    classes: Tuple[str, ...] = ()
    stats: SplitStats = field(default_factory=SplitStats)
    val_ratio: float = 0.0
    target_ratio: float = 0.0
    train_boxes: int = 0
    val_boxes: int = 0
    warnings: Tuple[str, ...] = ()

    @property
    def total(self) -> int:
        """Return the amount of images of both splits."""

        return len(self.train) + len(self.val)

    @property
    def train_count(self) -> int:
        """Return the amount of training images."""

        return len(self.train)

    @property
    def val_count(self) -> int:
        """Return the amount of validation images."""

        return len(self.val)


@dataclass(frozen=True)
class SplitSummary:
    """Counters of one finished archive write."""

    zip_path: str
    train_images: int = 0
    val_images: int = 0
    train_boxes: int = 0
    val_boxes: int = 0
    class_count: int = 0
    bytes: int = 0
    missing_images: int = 0
    missing_labels: int = 0
    val_ratio: float = 0.0
    target_ratio: float = 0.0
    seed: int = 0

    @property
    def images(self) -> int:
        """Return the amount of images of both splits."""

        return int(self.train_images) + int(self.val_images)

    @property
    def boxes(self) -> int:
        """Return the amount of target boxes of both splits."""

        return int(self.train_boxes) + int(self.val_boxes)


@dataclass(frozen=True)
class _ImageInfo:
    """Scan facts of one candidate image."""

    image_path: str
    image_relpath: str
    samples: Tuple[types.SampleSpec, ...]
    object_samples: Tuple[types.SampleSpec, ...]
    scope: str
    cluster_key: Optional[Tuple[str, int]]


@dataclass(frozen=True)
class _Group:
    """One duplicate group restricted to candidate images."""

    images: Tuple[str, ...]
    scope: str


def validate_split_options(options: SplitOptions) -> List[str]:
    """Return human readable problems of one split configuration."""

    problems: List[str] = []
    if not isinstance(options, SplitOptions):
        return ["拆分参数类型无效"]
    try:
        target = float(options.val_ratio)
        lower = float(options.min_ratio)
        upper = float(options.max_ratio)
        seed = int(options.seed)
    except (TypeError, ValueError):
        return ["拆分参数必须是数字"]
    if not 0.0 < lower < 1.0:
        problems.append("验证集比例下限必须在 0 到 1 之间")
    if not 0.0 < target < 1.0:
        problems.append("目标验证集比例必须在 0 到 1 之间")
    if not 0.0 < upper < 1.0:
        problems.append("验证集比例上限必须在 0 到 1 之间")
    if lower > target:
        problems.append("目标验证集比例不能低于下限")
    if target > upper:
        problems.append("目标验证集比例不能高于上限")
    if seed < 0:
        problems.append("随机种子不能为负数")
    classes_file = str(
        getattr(options, "classes_file", "") or ""
    ).strip()
    if not classes_file:
        problems.append("请选择类别文件（类别文件为必填项）")
    elif not os.path.isfile(classes_file):
        problems.append("类别文件不存在：{}".format(classes_file))
    return problems


def _round_half_up(value: float) -> int:
    """Return the nearest integer, half values rounded upward."""

    return int(math.floor(float(value) + 0.5))


def _bbox_area(sample: types.SampleSpec) -> float:
    """Return the bbox area of one sample."""

    bbox = sample.bbox or (0.0, 0.0, 0.0, 0.0)
    width = max(float(bbox[2]) - float(bbox[0]), 0.0)
    height = max(float(bbox[3]) - float(bbox[1]), 0.0)
    return width * height


def _cluster_key(
    sample: types.SampleSpec,
    analysis: Optional[types.AnalysisResult],
) -> Optional[Tuple[str, int]]:
    """Return the scope namespaced cluster key of one sample."""

    if sample is None or analysis is None:
        return None
    value = analysis.cluster_of.get(str(sample.sample_id))
    if value is None:
        return None
    try:
        cluster = int(value)
    except (TypeError, ValueError):
        return None
    return (str(sample.scope), cluster)


def _analysis_for(
    result: types.ClusterResult, scope: str
) -> Optional[types.AnalysisResult]:
    """Return one scope analysis without raising on odd results."""

    try:
        return result.analysis_for(scope)
    except (AttributeError, ValueError):
        return None


def _samples_by_relpath(
    result: types.ClusterResult,
) -> Dict[str, Tuple[types.SampleSpec, ...]]:
    """Return every sample of the run grouped by image relpath."""

    sources: List[types.SampleSpec] = []
    dataset = getattr(result, "dataset", None)
    if dataset is not None:
        sources.extend(getattr(dataset, "samples", None) or [])
    embeddings = getattr(result, "embeddings", None)
    if embeddings is not None:
        sources.extend(getattr(embeddings, "samples", None) or [])
    grouped: Dict[str, List[types.SampleSpec]] = {}
    seen = set()
    for sample in sources:
        sample_id = str(getattr(sample, "sample_id", "") or "")
        if not sample_id or sample_id in seen:
            continue
        relpath = str(getattr(sample, "image_relpath", "") or "")
        if not relpath:
            continue
        seen.add(sample_id)
        grouped.setdefault(relpath, []).append(sample)
    return {
        relpath: tuple(items) for relpath, items in grouped.items()
    }


def _sample_id_map(
    samples_by_relpath: Dict[str, Tuple[types.SampleSpec, ...]],
) -> Dict[str, types.SampleSpec]:
    """Return a sample_id to sample mapping."""

    result: Dict[str, types.SampleSpec] = {}
    for samples in samples_by_relpath.values():
        for sample in samples:
            result.setdefault(str(sample.sample_id), sample)
    return result


def _image_info(
    entry: zip_export.ExportEntry,
    samples_by_relpath: Dict[str, Tuple[types.SampleSpec, ...]],
    analyses: Dict[str, Optional[types.AnalysisResult]],
) -> _ImageInfo:
    """Build the scan facts of one candidate image."""

    samples = tuple(
        samples_by_relpath.get(str(entry.image_relpath), ())
    )
    object_samples = tuple(
        sample
        for sample in samples
        if sample.scope == types.SCOPE_OBJECT
    )
    scope = (
        types.SCOPE_OBJECT if object_samples else types.SCOPE_BACKGROUND
    )
    key: Optional[Tuple[str, int]] = None
    if object_samples:
        ordered = sorted(
            object_samples,
            key=lambda item: (
                -_bbox_area(item),
                int(getattr(item, "shape_index", -1)),
            ),
        )
        for sample in ordered:
            key = _cluster_key(
                sample, analyses.get(types.SCOPE_OBJECT)
            )
            if key is not None:
                break
    else:
        for sample in samples:
            if sample.scope == types.SCOPE_BACKGROUND:
                key = _cluster_key(
                    sample, analyses.get(types.SCOPE_BACKGROUND)
                )
                break
    return _ImageInfo(
        image_path=str(entry.image_path),
        image_relpath=str(entry.image_relpath),
        samples=samples,
        object_samples=object_samples,
        scope=scope,
        cluster_key=key,
    )


class _UnionFind:
    """Tiny disjoint set helper for duplicate group merging."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(int(size)))

    def find(self, node: int) -> int:
        """Return the representative of one node."""

        root = int(node)
        while self._parent[root] != root:
            self._parent[root] = self._parent[self._parent[root]]
            root = self._parent[root]
        return root

    def union(self, left: int, right: int) -> None:
        """Merge the sets of two nodes."""

        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self._parent[right_root] = left_root


def _collect_groups(
    result: types.ClusterResult,
    candidates: Sequence[zip_export.ExportEntry],
    sample_by_id: Dict[str, types.SampleSpec],
) -> List[_Group]:
    """Return duplicate groups restricted to existing candidate images."""

    allowed = {
        str(entry.image_relpath) for entry in candidates if entry
    }
    raw: List[_Group] = []
    for scope in types.SCOPES:
        analysis = _analysis_for(result, scope)
        if analysis is None:
            continue
        for group in getattr(analysis, "duplicates", None) or ():
            images: List[str] = []
            for member in getattr(group, "members", ()) or ():
                sample = sample_by_id.get(str(member))
                if sample is None:
                    continue
                relpath = str(
                    getattr(sample, "image_relpath", "") or ""
                )
                if relpath and relpath in allowed and relpath not in images:
                    images.append(relpath)
            if images:
                raw.append(_Group(tuple(images), str(scope)))
    if not raw:
        return []
    union = _UnionFind(len(raw))
    owner: Dict[str, int] = {}
    for index, group in enumerate(raw):
        for relpath in group.images:
            first = owner.get(relpath)
            if first is None:
                owner[relpath] = index
            else:
                union.union(first, index)
    merged: Dict[int, List[int]] = {}
    for index in range(len(raw)):
        merged.setdefault(union.find(index), []).append(index)
    groups: List[_Group] = []
    for nodes in merged.values():
        images: List[str] = []
        for node in nodes:
            for relpath in raw[node].images:
                if relpath not in images:
                    images.append(relpath)
        if len(images) >= 2:
            groups.append(_Group(tuple(images), raw[nodes[0]].scope))
    return groups


def _assign_duplicate_groups(
    groups: Sequence[_Group],
    target_count: int,
    multi_cluster_count: int,
    rng: random.Random,
) -> Tuple[Set[int], Set[int]]:
    """Assign whole duplicate groups to the two sides."""

    order = list(range(len(groups)))
    rng.shuffle(order)
    cap = max(0, int(target_count) - int(multi_cluster_count))
    fitting = [
        index
        for index in order
        if len(groups[index].images) <= cap
    ]
    if fitting:
        val_index = int(rng.choice(fitting))
    else:
        smallest = min(len(groups[index].images) for index in order)
        smallest_items = [
            index
            for index in order
            if len(groups[index].images) == smallest
        ]
        val_index = int(rng.choice(smallest_items))
    train_items = [index for index in order if index != val_index]
    train_index = int(rng.choice(train_items))
    val = {val_index}
    train = {train_index}
    val_count = len(groups[val_index].images)
    for index in order:
        if index in val or index in train:
            continue
        if val_count + len(groups[index].images) <= cap:
            val.add(index)
            val_count += len(groups[index].images)
        else:
            train.add(index)
    return val, train


def _cluster_units(
    remaining: Sequence[str],
    info_by_relpath: Dict[str, _ImageInfo],
) -> Tuple[List[Tuple[str, ...]], List[str], int, int]:
    """Return multi image clusters, deferred images and counters."""

    grouped: Dict[Tuple[str, int], List[str]] = {}
    deferred: List[str] = []
    unclustered = 0
    for relpath in remaining:
        info = info_by_relpath.get(relpath)
        key = info.cluster_key if info is not None else None
        if key is None:
            deferred.append(relpath)
            unclustered += 1
        else:
            grouped.setdefault(key, []).append(relpath)
    multi: List[Tuple[str, ...]] = []
    singleton = 0
    for images in grouped.values():
        if len(images) >= 2:
            multi.append(tuple(images))
        else:
            deferred.extend(images)
            singleton += 1
    return multi, deferred, singleton, unclustered


def _apportion(weights: Sequence[int], total: int) -> List[int]:
    """Distribute total units proportionally to integer weights."""

    count = len(weights)
    result = [0] * count
    if count == 0 or int(total) <= 0:
        return result
    capacity = sum(max(0, int(item)) for item in weights)
    total = min(int(total), capacity)
    weight_total = sum(int(item) for item in weights)
    if total <= 0 or weight_total <= 0:
        return result
    remainders: List[Tuple[int, int, int]] = []
    used = 0
    for index, raw_weight in enumerate(weights):
        weight = max(0, int(raw_weight))
        share = (total * weight) // weight_total
        result[index] = min(share, weight)
        used += result[index]
        remainders.append(
            ((total * weight) % weight_total, index, weight)
        )
    left = total - used
    remainders.sort(key=lambda item: (-item[0], item[1]))
    while left > 0:
        changed = False
        for _remainder, index, weight in remainders:
            if left <= 0:
                break
            if result[index] < weight:
                result[index] += 1
                left -= 1
                changed = True
        if not changed:
            break
    return result


def _cluster_quotas(
    multi: Sequence[Tuple[str, ...]],
    deferred: Sequence[str],
    val_duplicate: int,
    target_count: int,
) -> Tuple[List[int], int]:
    """Return the validation quota of every cluster and of the pool."""

    base = len(multi)
    if target_count < val_duplicate + base:
        return [1] * len(multi), 0
    extra = int(target_count) - int(val_duplicate) - int(base)
    capacities = [max(0, len(unit) - 2) for unit in multi]
    capacity_total = sum(capacities)
    to_multi = min(max(extra, 0), capacity_total)
    allocation = _apportion(capacities, to_multi)
    quotas = [1 + int(value) for value in allocation]
    pool = min(max(extra - to_multi, 0), len(deferred))
    return quotas, int(pool)


def _bounds_counts(
    count: int, options: SplitOptions
) -> Tuple[int, int]:
    """Return the inclusive integer bounds of the validation count."""

    lower = int(
        math.ceil(float(options.min_ratio) * count - _EPSILON)
    )
    upper = int(
        math.floor(float(options.max_ratio) * count + _EPSILON)
    )
    lower = max(lower, 1)
    upper = min(upper, count - 1)
    return lower, upper


def _violation(
    val_count: int,
    total: int,
    lower: int,
    upper: int,
) -> float:
    """Return how far a validation count is outside its bounds."""

    if val_count < lower:
        return float(lower - val_count) / float(max(total, 1))
    if val_count > upper:
        return float(val_count - upper) / float(max(total, 1))
    return 0.0


def _repair(
    split: Dict[str, str],
    groups: Sequence[_Group],
    group_split: Dict[int, str],
    multi: Sequence[Tuple[str, ...]],
    deferred: Sequence[str],
    options: SplitOptions,
    lower: int,
    upper: int,
    rng: random.Random,
) -> None:
    """Move whole units until the validation count is inside bounds."""

    total = len(split)
    target = float(options.val_ratio)
    for _step in range(total + len(groups) + 8):
        val_count = sum(
            1 for side in split.values() if side == VAL_DIRNAME
        )
        violation = _violation(val_count, total, lower, upper)
        if violation <= 0.0:
            return
        over = val_count > upper
        moves: List[Tuple[str, object, int]] = []
        if over:
            for relpath in deferred:
                if split.get(relpath) == VAL_DIRNAME:
                    moves.append(("image", relpath, -1))
            for unit in multi:
                values = [
                    relpath
                    for relpath in unit
                    if split.get(relpath) == VAL_DIRNAME
                ]
                if len(values) > 1:
                    moves.append(
                        ("image", rng.choice(values), -1)
                    )
            val_groups = [
                index
                for index, side in group_split.items()
                if side == VAL_DIRNAME
            ]
            if len(val_groups) > 1:
                for index in val_groups:
                    moves.append(("group", index, -1))
        else:
            for relpath in deferred:
                if split.get(relpath) == TRAIN_DIRNAME:
                    moves.append(("image", relpath, 1))
            for unit in multi:
                values = [
                    relpath
                    for relpath in unit
                    if split.get(relpath) == TRAIN_DIRNAME
                ]
                if len(values) > 1:
                    moves.append(
                        ("image", rng.choice(values), 1)
                    )
            train_groups = [
                index
                for index, side in group_split.items()
                if side == TRAIN_DIRNAME
            ]
            if len(train_groups) > 1:
                for index in train_groups:
                    moves.append(("group", index, 1))
        if not moves:
            break
        rng.shuffle(moves)
        best_move: Optional[Tuple[str, object, int]] = None
        best_score: Optional[Tuple[float, float]] = None
        for move in moves:
            kind, value, direction = move
            if kind == "group":
                index = int(value)
                delta = len(groups[index].images) * direction
            else:
                delta = int(direction)
            new_count = val_count + delta
            new_violation = _violation(
                new_count, total, lower, upper
            )
            if new_violation >= violation - _EPSILON:
                continue
            score = (
                new_violation,
                abs(float(new_count) / float(total) - target),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_move = move
        if best_move is None:
            break
        kind, value, _direction = best_move
        if kind == "group":
            index = int(value)
            new_side = (
                TRAIN_DIRNAME
                if group_split[index] == VAL_DIRNAME
                else VAL_DIRNAME
            )
            group_split[index] = new_side
            for relpath in groups[index].images:
                split[relpath] = new_side
        else:
            relpath = str(value)
            split[relpath] = (
                TRAIN_DIRNAME
                if split[relpath] == VAL_DIRNAME
                else VAL_DIRNAME
            )
    val_count = sum(
        1 for side in split.values() if side == VAL_DIRNAME
    )
    if val_count < lower or val_count > upper:
        raise SplitRefused(
            "无法在验证集比例 [{:.1%}, {:.1%}] 内完成拆分："
            "实际只能做到 {} / {} 张（{:.1%}）；"
            "重复组整组约束或多图簇每边至少 1 张把比例顶住了。"
            "请调整比例区间、处理重复数据或删除部分图片后重试。".format(
                float(options.min_ratio),
                float(options.max_ratio),
                val_count,
                total,
                float(val_count) / float(max(total, 1)),
            )
        )


def _label_key(relpath: str) -> str:
    """Return the case folded archive stem of one image relpath."""

    normalized = str(relpath).replace(chr(92), "/")
    return os.path.splitext(normalized)[0].casefold()


def _check_label_collisions(
    entries: Sequence[SplitEntry], side: str
) -> None:
    """Refuse two images of one side that would share a label file."""

    seen: Dict[str, str] = {}
    for entry in entries:
        key = _label_key(entry.image_relpath)
        previous = seen.get(key)
        if previous is not None:
            raise SplitRefused(
                "图片 {} 与 {} 在同一侧共享标签名 {}，"
                "YOLO 会互相覆盖；请先重命名其中一张或把它们放到"
                "不同子目录后重试。".format(
                    previous,
                    entry.image_relpath,
                    key + _LABEL_SUFFIX,
                )
            )
        seen[key] = entry.image_relpath


def _object_label_rows(
    info: _ImageInfo,
    class_index: Dict[str, int],
    records: Dict[str, types.ImageRecord],
) -> Tuple[Tuple[str, ...], int]:
    """Return the formatted YOLO rows and the invalid box count."""

    record = records.get(info.image_relpath)
    rows: List[str] = []
    invalid = 0
    samples = sorted(
        info.object_samples,
        key=lambda item: int(getattr(item, "shape_index", -1)),
    )
    for sample in samples:
        width = int(getattr(sample, "width", 0) or 0)
        height = int(getattr(sample, "height", 0) or 0)
        if width < 1 and record is not None:
            width = int(getattr(record, "width", 0) or 0)
        if height < 1 and record is not None:
            height = int(getattr(record, "height", 0) or 0)
        label = str(getattr(sample, "label", "") or "")
        class_id = class_index.get(label)
        if width < 1 or height < 1 or class_id is None:
            invalid += 1
            continue
        bbox = getattr(sample, "bbox", None) or (0.0, 0.0, 0.0, 0.0)
        try:
            x0 = max(0.0, min(float(width), float(bbox[0])))
            y0 = max(0.0, min(float(height), float(bbox[1])))
            x1 = max(0.0, min(float(width), float(bbox[2])))
            y1 = max(0.0, min(float(height), float(bbox[3])))
        except (TypeError, ValueError, IndexError):
            invalid += 1
            continue
        box_width = x1 - x0
        box_height = y1 - y0
        if box_width <= _EPSILON or box_height <= _EPSILON:
            invalid += 1
            continue
        x_center = (x0 + x1) / (2.0 * float(width))
        y_center = (y0 + y1) / (2.0 * float(height))
        norm_width = box_width / float(width)
        norm_height = box_height / float(height)
        rows.append(
            "{} {:.6f} {:.6f} {:.6f} {:.6f}".format(
                int(class_id),
                max(0.0, min(1.0, x_center)),
                max(0.0, min(1.0, y_center)),
                max(0.0, min(1.0, norm_width)),
                max(0.0, min(1.0, norm_height)),
            )
        )
    return tuple(rows), invalid


def _max_objects(result: types.ClusterResult) -> int:
    """Return the configured per image target limit."""

    config = getattr(result, "config", None)
    dataset = getattr(config, "dataset", None)
    try:
        return int(
            getattr(dataset, "max_objects_per_image", 0) or 0
        )
    except (TypeError, ValueError):
        return 0


def _load_classes_file(path: str) -> Tuple[str, ...]:
    """Read one class list, one non-empty name per line."""

    target = str(path or "").strip()
    if not target:
        raise SplitRefused("类别文件路径为空")
    try:
        with open(target, "r", encoding="utf-8-sig") as handle:
            text = handle.read()
    except UnicodeDecodeError as error:
        raise SplitRefused(
            "类别文件不是 UTF-8 编码：{}；请重新保存为 UTF-8。".format(
                error
            )
        ) from error
    except OSError as error:
        raise SplitRefused(
            "类别文件无法读取：{}".format(error)
        ) from error
    names: List[str] = []
    seen = set()
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        name = str(raw_line).strip()
        if not name:
            raise SplitRefused(
                "类别文件第 {} 行为空：".format(line_number)
                + "请删除空行（行号就是 YOLO 类别 ID）"
            )
        if name in seen:
            raise SplitRefused(
                "类别文件包含重复类别：{}".format(name)
            )
        seen.add(name)
        names.append(name)
    if not names:
        raise SplitRefused("类别文件为空：请每行写一个类别名")
    return tuple(names)


def build_split_plan(
    result: Optional[types.ClusterResult],
    marked: Iterable[str],
    options: SplitOptions,
) -> SplitPlan:
    """Build one train/val split from a completed analysis result."""

    if result is None:
        raise SplitRefused("没有可拆分的分析结果")
    problems = validate_split_options(options)
    if problems:
        raise SplitRefused("拆分参数无效：{}".format("；".join(problems)))
    dataset = getattr(result, "dataset", None)
    if dataset is None:
        raise SplitRefused("没有可拆分的分析结果")
    base = zip_export.build_export_plan(result, marked)
    candidates = list(base.valid)
    total = len(candidates)
    if total < 2:
        raise SplitRefused(
            "至少需要 2 张可拆分图片，当前只有 {} 张".format(total)
        )
    lower, upper = _bounds_counts(total, options)
    if lower > upper:
        raise SplitRefused(
            "当前 {} 张图片无法满足验证集比例 [{:.1%}, {:.1%}]："
            "至少需要 {} 张验证图，最多只能有 {} 张；"
            "请调整比例区间。".format(
                total,
                float(options.min_ratio),
                float(options.max_ratio),
                lower,
                upper,
            )
        )
    samples_by_relpath = _samples_by_relpath(result)
    sample_by_id = _sample_id_map(samples_by_relpath)
    analyses = {
        types.SCOPE_OBJECT: _analysis_for(
            result, types.SCOPE_OBJECT
        ),
        types.SCOPE_BACKGROUND: _analysis_for(
            result, types.SCOPE_BACKGROUND
        ),
    }
    info_by_relpath: Dict[str, _ImageInfo] = {}
    order: List[str] = []
    for entry in candidates:
        relpath = str(entry.image_relpath)
        info_by_relpath[relpath] = _image_info(
            entry, samples_by_relpath, analyses
        )
        order.append(relpath)
    groups = _collect_groups(result, candidates, sample_by_id)
    if len(groups) == 1:
        raise SplitRefused(
            "严格模式要求训练集和验证集各至少有 1 个重复组；"
            "当前只有 1 个重复组（{} 张图片），无法整组拆到两边。"
            "请先处理重复数据、标记删除其中一组或调整重复阈值后"
            "重新分析。".format(len(groups[0].images))
        )
    group_images = {
        relpath for group in groups for relpath in group.images
    }
    remaining = [
        relpath for relpath in order if relpath not in group_images
    ]
    multi, deferred, singleton, unclustered = _cluster_units(
        remaining, info_by_relpath
    )
    target_count = _round_half_up(total * float(options.val_ratio))
    target_count = min(max(target_count, 1), total - 1)
    rng = random.Random(int(options.seed))
    if groups:
        val_groups, train_groups = _assign_duplicate_groups(
            groups, target_count, len(multi), rng
        )
    else:
        val_groups, train_groups = set(), set()
    split: Dict[str, str] = {}
    stage: Dict[str, str] = {}
    group_split: Dict[int, str] = {}
    for index, group in enumerate(groups):
        side = (
            VAL_DIRNAME if index in val_groups else TRAIN_DIRNAME
        )
        group_split[index] = side
        for relpath in group.images:
            split[relpath] = side
            stage[relpath] = "duplicate"
    val_duplicate = sum(
        1
        for index in val_groups
        for _relpath in groups[index].images
    )
    quotas, pool_quota = _cluster_quotas(
        multi, deferred, val_duplicate, target_count
    )
    for unit, quota in zip(multi, quotas):
        images = list(unit)
        rng.shuffle(images)
        for position, relpath in enumerate(images):
            side = VAL_DIRNAME if position < quota else TRAIN_DIRNAME
            split[relpath] = side
            stage[relpath] = "cluster"
    deferred_images = list(deferred)
    rng.shuffle(deferred_images)
    for position, relpath in enumerate(deferred_images):
        side = (
            VAL_DIRNAME if position < pool_quota else TRAIN_DIRNAME
        )
        split[relpath] = side
        stage[relpath] = "deferred"
    missing = [
        relpath for relpath in order if relpath not in split
    ]
    if missing:
        raise SplitRefused(
            "拆分内部状态不一致：{} 张图片没有分配".format(
                len(missing)
            )
        )
    _repair(
        split,
        groups,
        group_split,
        multi,
        deferred,
        options,
        lower,
        upper,
        rng,
    )
    val_count = sum(
        1 for side in split.values() if side == VAL_DIRNAME
    )
    if val_count < lower or val_count > upper:
        raise SplitRefused(
            "最终验证集比例 {:.1%} 超出允许区间 [{:.1%}, {:.1%}]"
            "（{} / {} 张），已拒绝导出。".format(
                float(val_count) / float(total),
                float(options.min_ratio),
                float(options.max_ratio),
                val_count,
                total,
            )
        )
    dataset_class_names = sorted(
        {
            str(sample.label)
            for info in info_by_relpath.values()
            for sample in info.object_samples
            if str(getattr(sample, "label", "") or "")
        },
        key=lambda text: (text.casefold(), text),
    )
    if not dataset_class_names:
        raise SplitRefused(
            "没有可导出的目标标注：候选图片都是背景图。"
            "YOLO 训练至少需要 1 个目标类别。"
        )
    classes_file = str(options.classes_file or "").strip()
    if not classes_file:
        raise SplitRefused(
            "请选择类别文件（类别文件为必填项）"
        )
    class_names = _load_classes_file(classes_file)
    provided = set(class_names)
    missing = [
        name
        for name in dataset_class_names
        if name not in provided
    ]
    if missing:
        suffix = "…" if len(missing) > 10 else ""
        raise SplitRefused(
            "类别文件缺少数据集中的标签：{}；"
            "请把缺失类别补进文件后重试。".format(
                "、".join(missing[:10]) + suffix
            )
        )
    class_index = {
        name: index for index, name in enumerate(class_names)
    }
    records = {
        str(getattr(record, "image_relpath", "") or ""): record
        for record in getattr(dataset, "records", None) or ()
    }
    train_entries: List[SplitEntry] = []
    val_entries: List[SplitEntry] = []
    invalid_boxes = 0
    warnings: List[str] = []
    for relpath in order:
        info = info_by_relpath[relpath]
        rows, invalid = _object_label_rows(
            info, class_index, records
        )
        invalid_boxes += invalid
        if info.object_samples and not rows:
            warnings.append(
                "{}：目标框尺寸无效，已写空标签".format(relpath)
            )
        entry = SplitEntry(
            image_path=info.image_path,
            image_relpath=relpath,
            scope=info.scope,
            labels=rows,
            box_count=len(rows),
        )
        if split[relpath] == VAL_DIRNAME:
            val_entries.append(entry)
        else:
            train_entries.append(entry)
    _check_label_collisions(train_entries, TRAIN_DIRNAME)
    _check_label_collisions(val_entries, VAL_DIRNAME)
    duplicate_train = sum(
        1
        for index, side in group_split.items()
        if side == TRAIN_DIRNAME
        for _relpath in groups[index].images
    )
    duplicate_val = sum(
        1
        for index, side in group_split.items()
        if side == VAL_DIRNAME
        for _relpath in groups[index].images
    )
    cluster_train = sum(
        1
        for unit in multi
        for relpath in unit
        if split[relpath] == TRAIN_DIRNAME
    )
    cluster_val = sum(
        1
        for unit in multi
        for relpath in unit
        if split[relpath] == VAL_DIRNAME
    )
    deferred_train = sum(
        1
        for relpath in deferred
        if split[relpath] == TRAIN_DIRNAME
    )
    deferred_val = sum(
        1
        for relpath in deferred
        if split[relpath] == VAL_DIRNAME
    )
    object_images = sum(
        1 for info in info_by_relpath.values()
        if info.scope == types.SCOPE_OBJECT
    )
    max_objects = _max_objects(result)
    if max_objects > 0:
        warnings.append(
            "每图最大目标数为 {}，YOLO 标签只包含分析保留的前 {} 个"
            "目标；要导出完整标签请把该值设为 0 后重新分析。".format(
                max_objects, max_objects
            )
        )
    if base.missing_images:
        warnings.append(
            "缺失图片 {} 张已跳过，比例按剩余候选图片计算".format(
                int(base.missing_images)
            )
        )
    if invalid_boxes:
        warnings.append(
            "{} 个目标框尺寸/坐标无效，已跳过".format(invalid_boxes)
        )
    stats = SplitStats(
        total_images=total,
        object_images=object_images,
        background_images=total - object_images,
        marked_images=len(base.deleted),
        missing_images=int(base.missing_images),
        missing_labels=int(base.missing_labels),
        duplicate_groups=len(groups),
        duplicate_images=len(group_images),
        duplicate_train_images=duplicate_train,
        duplicate_val_images=duplicate_val,
        multi_clusters=len(multi),
        singleton_clusters=singleton,
        unclustered_images=unclustered,
        cluster_images=sum(len(unit) for unit in multi),
        cluster_train_images=cluster_train,
        cluster_val_images=cluster_val,
        deferred_images=len(deferred),
        deferred_train_images=deferred_train,
        deferred_val_images=deferred_val,
    )
    train_boxes = sum(entry.box_count for entry in train_entries)
    val_boxes = sum(entry.box_count for entry in val_entries)
    if int(train_boxes) + int(val_boxes) == 0:
        raise SplitRefused(
            "没有任何可转换的目标框：所有目标都缺少有效尺寸或坐标。"
            "请检查标注后重新分析。"
        )
    return SplitPlan(
        options=options,
        train=tuple(train_entries),
        val=tuple(val_entries),
        classes=tuple(class_names),
        stats=stats,
        val_ratio=float(val_count) / float(total),
        target_ratio=float(options.val_ratio),
        train_boxes=int(train_boxes),
        val_boxes=int(val_boxes),
        warnings=tuple(warnings),
    )


def _percent(value: float) -> str:
    """Return one 0..1 ratio as a one decimal percent text."""

    return "{:.1f}%".format(float(value) * 100.0)


def _classes_bytes(plan: SplitPlan) -> bytes:
    """Return the UTF-8 class.txt payload of one split plan."""

    if not plan.classes:
        return b""
    return (_NL.join(plan.classes) + _NL).encode("utf-8")


def _yaml_bytes(plan: SplitPlan) -> bytes:
    """Return the UTF-8 data.yaml payload of one split plan."""

    import yaml

    document = {
        "train": "{}/{}".format(IMAGES_DIRNAME, TRAIN_DIRNAME),
        "val": "{}/{}".format(IMAGES_DIRNAME, VAL_DIRNAME),
        "nc": len(plan.classes),
        "names": {
            index: name
            for index, name in enumerate(plan.classes)
        },
    }
    header = _NL.join(
        (
            "# X-AnyLabeling 聚类分析：训练/验证拆分",
            "# 图片数: 训练 {} / 验证 {}; 实际验证占比: {}; "
            "目标: {}; 允许: {}-{}; seed: {}".format(
                plan.train_count,
                plan.val_count,
                _percent(plan.val_ratio),
                _percent(plan.target_ratio),
                _percent(plan.options.min_ratio),
                _percent(plan.options.max_ratio),
                int(plan.options.seed),
            ),
        )
    ) + _NL
    body = yaml.safe_dump(
        document,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    return (header + body).encode("utf-8")


def default_split_name(
    dataset_dir: str,
    now: Optional[datetime.datetime] = None,
) -> str:
    """Return the default YOLO split archive name of one dataset."""

    root = str(dataset_dir or "").strip()
    name = "dataset"
    if root:
        basename = os.path.basename(os.path.normpath(root))
        if basename and basename not in (".", ".."):
            name = basename
    moment = datetime.datetime.now() if now is None else now
    stamp = moment.strftime("%Y%m%d_%H%M%S")
    return "{}_yolo_split_{}.zip".format(name, stamp)


def export_split_zip(
    zip_path: str,
    plan: SplitPlan,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> SplitSummary:
    """Write one split plan into a fresh YOLO dataset zip."""

    target = os.path.abspath(os.path.normpath(str(zip_path)))
    if os.path.exists(target):
        raise FileExistsError("目标文件已存在：{}".format(target))
    part_path = target + zip_export.PART_SUFFIX
    train = tuple(plan.train)
    val = tuple(plan.val)
    total = len(train) + len(val)
    yaml_payload = _yaml_bytes(plan)
    classes_payload = _classes_bytes(plan)
    written_bytes = 0
    done = 0
    groups = ((TRAIN_DIRNAME, train), (VAL_DIRNAME, val))
    with zipfile.ZipFile(
        part_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for side, entries in groups:
            for entry in entries:
                if is_cancelled is not None and is_cancelled():
                    raise SplitCancelled("已取消")
                relpath = str(entry.image_relpath).replace(chr(92), "/")
                image_arcname = "{}/{}/{}".format(
                    IMAGES_DIRNAME, side, relpath
                )
                image_path = str(entry.image_path)
                written_bytes += os.path.getsize(image_path)
                archive.write(image_path, arcname=image_arcname)
                label_relpath = (
                    os.path.splitext(relpath)[0] + _LABEL_SUFFIX
                )
                label_arcname = "{}/{}/{}".format(
                    LABELS_DIRNAME, side, label_relpath
                )
                label_text = _NL.join(entry.labels)
                if label_text:
                    label_text += _NL
                label_payload = label_text.encode("utf-8")
                archive.writestr(label_arcname, label_payload)
                written_bytes += len(label_payload)
                done += 1
                if progress is not None:
                    progress(
                        done,
                        total,
                        "打包 {}/{}：{}/{}".format(
                            done, total, side, relpath
                        ),
                    )
        archive.writestr(YAML_NAME, yaml_payload)
        written_bytes += len(yaml_payload)
        archive.writestr(CLASSES_NAME, classes_payload)
        written_bytes += len(classes_payload)
    os.replace(part_path, target)
    return SplitSummary(
        zip_path=target,
        train_images=len(train),
        val_images=len(val),
        train_boxes=int(plan.train_boxes),
        val_boxes=int(plan.val_boxes),
        class_count=len(plan.classes),
        bytes=int(written_bytes),
        missing_images=int(plan.stats.missing_images),
        missing_labels=int(plan.stats.missing_labels),
        val_ratio=float(plan.val_ratio),
        target_ratio=float(plan.target_ratio),
        seed=int(plan.options.seed),
    )

