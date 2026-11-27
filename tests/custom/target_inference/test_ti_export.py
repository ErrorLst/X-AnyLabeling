"""Directory export tests."""

import glob
import json
import os
import os.path as osp

import pytest

from anylabeling.custom.target_inference import config, exporter
from anylabeling.custom.target_inference.types import (
    ImageItem,
    Prediction,
)

from _fakes import make_dataset, write_image


def _item(root, relpath):
    image = osp.join(root, *relpath.split("/"))
    return ImageItem(
        relpath=relpath,
        image_path=image,
        width=80,
        height=60,
    )


def _prediction(label="scratch", score=0.9, polygon=False):
    points = [(5, 5), (25, 5), (25, 20)] if polygon else [(5, 5), (25, 20)]
    return Prediction(
        label=label,
        score=score,
        points=points,
        bbox=(5, 5, 25, 20),
        shape_type="polygon" if polygon else "rectangle",
    )


def _dataset(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    items = {
        "a.jpg": _item(root, "a.jpg"),
        "b.jpg": _item(root, "b.jpg"),
        "sub/c.jpg": _item(root, "sub/c.jpg"),
    }
    return root, items


def test_output_contains_only_hits_with_json(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(ti_work, "out")
    result = exporter.export_directory(
        root,
        items,
        {
            "a.jpg": [_prediction()],
            "sub/c.jpg": [_prediction("dent", 0.7)],
        },
        target,
        "detect",
        0.5,
        ["scratch", "dent"],
    )
    assert result.output_dir == target
    assert result.images == 2
    assert result.targets == 2
    assert osp.isfile(osp.join(target, "a.jpg"))
    assert osp.isfile(osp.join(target, "a.json"))
    assert osp.isfile(osp.join(target, "c.jpg"))
    assert osp.isfile(osp.join(target, "c.json"))
    assert not osp.exists(osp.join(target, "b.jpg"))
    assert not osp.exists(osp.join(target, "sub"))
    source = open(osp.join(root, "a.jpg"), "rb").read()
    assert open(osp.join(target, "a.jpg"), "rb").read() == source
    doc = json.load(open(osp.join(target, "a.json"), encoding="utf-8"))
    assert doc["imagePath"] == "a.jpg"
    assert doc["shapes"][0]["score"] == 0.9


def test_flat_output_renames_name_collisions(ti_work):
    root, items = _dataset(ti_work)
    sub_image = write_image(osp.join(root, "sub", "a.jpg"))
    items["sub/a.jpg"] = ImageItem(
        relpath="sub/a.jpg",
        image_path=sub_image,
        width=80,
        height=60,
    )
    target = osp.join(ti_work, "flat")
    exporter.export_directory(
        root,
        items,
        {
            "a.jpg": [_prediction()],
            "sub/a.jpg": [_prediction()],
        },
        target,
        "detect",
        0.5,
        ["scratch"],
    )
    assert osp.isfile(osp.join(target, "a.jpg"))
    assert osp.isfile(osp.join(target, "a_2.jpg"))
    assert osp.isfile(osp.join(target, "a.json"))
    assert osp.isfile(osp.join(target, "a_2.json"))
    doc = json.load(open(osp.join(target, "a_2.json"), encoding="utf-8"))
    assert doc["imagePath"] == "a_2.jpg"


def test_no_hits_creates_no_directory(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(ti_work, "empty")
    result = exporter.export_directory(
        root, items, {"a.jpg": []}, target, "detect", 0.5, ["scratch"]
    )
    assert result.output_dir == ""
    assert not osp.exists(target)


def test_non_empty_output_is_rejected(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(ti_work, "out")
    os.makedirs(target)
    with open(osp.join(target, "old.txt"), "w", encoding="utf-8") as handle:
        handle.write("old")
    with pytest.raises(config.TargetInferenceError):
        exporter.export_directory(
            root,
            items,
            {"a.jpg": [_prediction()]},
            target,
            "detect",
            0.5,
            ["scratch"],
        )


def test_empty_existing_output_is_used(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(ti_work, "out")
    os.makedirs(target)
    exporter.export_directory(
        root,
        items,
        {"a.jpg": [_prediction()]},
        target,
        "detect",
        0.5,
        ["scratch"],
    )
    assert osp.isfile(osp.join(target, "a.jpg"))


def test_output_inside_input_is_rejected(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(root, "out")
    with pytest.raises(config.TargetInferenceError):
        exporter.export_directory(
            root,
            items,
            {"a.jpg": [_prediction()]},
            target,
            "detect",
            0.5,
            ["scratch"],
        )


def test_cancel_leaves_no_output_or_part(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(ti_work, "cancelled")
    token = config.CancelToken()
    token.set()
    with pytest.raises(config.TargetInferenceCancelled):
        exporter.export_directory(
            root,
            items,
            {"a.jpg": [_prediction()]},
            target,
            "detect",
            0.5,
            ["scratch"],
            cancel=token,
        )
    assert not osp.exists(target)
    assert glob.glob(target + ".part-*") == []


def test_polygon_is_written_for_segment(ti_work):
    root, items = _dataset(ti_work)
    target = osp.join(ti_work, "seg")
    exporter.export_directory(
        root,
        items,
        {"a.jpg": [_prediction(polygon=True)]},
        target,
        "segment",
        0.5,
        ["scratch"],
    )
    doc = json.load(open(osp.join(target, "a.json"), encoding="utf-8"))
    assert doc["shapes"][0]["shape_type"] == "polygon"
    assert len(doc["shapes"][0]["points"]) == 3


def test_suggest_output_dir_is_unique(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    first = exporter.suggest_output_dir(root)
    assert first.endswith("data_targets")
    with open(first, "wb") as handle:
        handle.write(b"x")
    second = exporter.suggest_output_dir(root)
    assert second != first
    assert second.endswith("data_targets-1")
