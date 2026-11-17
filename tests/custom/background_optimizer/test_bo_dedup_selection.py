"""DINO grouping and sampling tests."""

import numpy as np

from anylabeling.custom.background_optimizer import config, dedup, selection
from anylabeling.custom.background_optimizer.types import FpSample


def _sample(identifier, vector, label="scratch", relpath=None):
    return FpSample(
        pred_id=identifier,
        relpath=relpath or identifier.split("#")[0] + ".jpg",
        image_path="",
        label=label,
        bbox=(0, 0, 10, 10),
        vector=np.asarray(vector, dtype=np.float32),
    )


def test_near_duplicates_form_one_group():
    samples = [
        _sample("a#p0", [1.0, 0.0, 0.0]),
        _sample("b#p0", [0.99, 0.01, 0.0]),
        _sample("c#p0", [0.0, 1.0, 0.0]),
    ]
    groups = dedup.build_groups(samples, threshold=0.95, knn=2)
    assert len(groups) == 2
    sizes = sorted(len(group.members) for group in groups)
    assert sizes == [1, 2]


def test_same_class_flag_keeps_labels_apart():
    samples = [
        _sample("a#p0", [1.0, 0.0], "x"),
        _sample("b#p0", [1.0, 0.0], "y"),
    ]
    separate = dedup.build_groups(samples, threshold=0.9, same_class=True)
    merged = dedup.build_groups(samples, threshold=0.9, same_class=False)
    assert len(separate) == 2
    assert len(merged) == 1


def test_ratio_and_count_sampling_are_deterministic():
    pool = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    first = selection.plan_selection(
        pool, mode="ratio", ratio=0.5, seed=7
    )
    second = selection.plan_selection(
        pool, mode="ratio", ratio=0.5, seed=7
    )
    assert first.selected == second.selected
    assert len(first.selected) == 2
    counted = selection.plan_selection(
        pool, mode="count", count=3, seed=7
    )
    assert len(counted.selected) == 3
    zero = selection.plan_selection(
        pool, mode="count", count=0, seed=7
    )
    assert zero.selected == []


def test_candidate_images_are_unique():
    samples = [
        _sample("a#p0", [1.0, 0.0]),
        _sample("a#p1", [0.0, 1.0]),
        _sample("b#p0", [0.5, 0.5]),
    ]
    groups = dedup.build_groups(samples, threshold=0.99)
    assert dedup.candidate_images(groups) == ["a.jpg", "b.jpg"]
