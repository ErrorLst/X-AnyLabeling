"""Tests of the valid data zip exporter of the results page."""

import datetime
import os
import zipfile

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import (
    config,
    indexing,
    types,
    zip_export,
)

STAMP = "20261102_224235"
FIXED_NOW = datetime.datetime(2026, 11, 2, 22, 42, 35)


def _scan(root):
    """Scan one test dataset and return its index."""

    options = config.DatasetOptions(dataset_dir=str(root))
    return indexing.scan_dataset(root, options)


def _result(index):
    """Return a minimal analysis result carrying a dataset index."""

    return types.ClusterResult(dataset=index)


def _read_bytes(path):
    """Return the bytes of one file."""

    with open(path, "rb") as handle:
        return handle.read()


def _write_bytes(path, data):
    """Write raw bytes below the scratch directory and return the path."""

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def _shapes(ca_fakes, label="cat", count=1):
    """Return ``count`` valid rectangle shapes of one label."""

    return [
        ca_fakes.rect_shape(
            label, 1.0 + index, 2.0, 10.0 + index, 9.0
        )
        for index in range(count)
    ]


def _pair_specs(ca_fakes, relpaths, label="cat", count=1):
    """Return one image/label dataset spec per relpath."""

    return [
        {"relpath": relpath, "shapes": _shapes(ca_fakes, label, count)}
        for relpath in relpaths
    ]


def _sample(image_path, relpath, shape_index):
    """Return one object sample pointing at an existing image."""

    return types.SampleSpec(
        sample_id=types.make_sample_id(
            types.SCOPE_OBJECT, relpath, shape_index
        ),
        scope=types.SCOPE_OBJECT,
        kind=types.KIND_TARGET,
        image_path=image_path,
        image_relpath=relpath,
        label="cat",
        shape_type="rectangle",
        shape_index=shape_index,
        bbox=(0.0, 0.0, 10.0, 10.0),
    )


def test_build_plan_splits_valid_and_deleted_entries(
    ca_work, ca_fakes
):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(
        root, _pair_specs(ca_fakes, ["a.jpg", "b.jpg", "sub/c.jpg"])
    )
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), {"b.jpg"})
    assert [entry.image_relpath for entry in plan.valid] == [
        "a.jpg",
        "sub/c.jpg",
    ]
    assert [entry.label_relpath for entry in plan.valid] == [
        "a.json",
        "sub/c.json",
    ]
    assert [entry.image_relpath for entry in plan.deleted] == [
        "b.jpg"
    ]
    assert plan.deleted[0].label_relpath == "b.json"
    assert plan.total == 3
    assert plan.missing_images == 0
    assert plan.missing_labels == 0


def test_build_plan_keeps_subdirectories_and_scan_order(
    ca_work, ca_fakes
):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(
        root,
        _pair_specs(
            ca_fakes,
            ["b.jpg", "a.jpg", "sub/c.jpg", "sub/deeper/d.jpg"],
        ),
    )
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), set())
    assert [entry.image_relpath for entry in plan.entries] == [
        "a.jpg",
        "b.jpg",
        "sub/c.jpg",
        "sub/deeper/d.jpg",
    ]
    for entry in plan.entries:
        expected = os.path.join(root, *entry.image_relpath.split("/"))
        assert entry.image_path == expected
        if os.sep != "/":
            assert os.sep not in entry.image_relpath


def test_build_plan_exports_image_without_label(ca_work, ca_fakes):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(root, [{"relpath": "plain.jpg"}])
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), set())
    assert [entry.image_relpath for entry in plan.entries] == [
        "plain.jpg"
    ]
    entry = plan.entries[0]
    assert entry.image_path == os.path.join(root, "plain.jpg")
    assert entry.label_path == ""
    assert entry.label_relpath == ""
    assert plan.missing_labels == 0


def test_build_plan_skips_missing_images(ca_work, ca_fakes):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(root, _pair_specs(ca_fakes, ["a.jpg", "b.jpg"]))
    index = _scan(root)
    index.records.insert(
        1,
        types.ImageRecord(
            image_relpath="gone.jpg",
            image_path=os.path.join(root, "gone.jpg"),
            label_path=os.path.join(root, "gone.json"),
        ),
    )
    index.records.append(
        types.ImageRecord(image_relpath="", image_path="")
    )
    plan = zip_export.build_export_plan(_result(index), set())
    assert [entry.image_relpath for entry in plan.entries] == [
        "a.jpg",
        "b.jpg",
    ]
    assert plan.missing_images == 2
    assert plan.missing_labels == 0
    assert plan.deleted == ()


def test_build_plan_keeps_image_when_label_is_missing(
    ca_work, ca_fakes
):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(root, _pair_specs(ca_fakes, ["a.jpg"]))
    index = _scan(root)
    index.records[0].label_path = os.path.join(root, "gone.json")
    plan = zip_export.build_export_plan(_result(index), set())
    assert len(plan.entries) == 1
    entry = plan.entries[0]
    assert entry.image_relpath == "a.jpg"
    assert os.path.isfile(entry.image_path)
    assert entry.label_path == ""
    assert entry.label_relpath == ""
    assert plan.missing_labels == 1
    assert plan.missing_images == 0


def test_build_plan_falls_back_to_samples_deduplicated(
    ca_work, ca_fakes
):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(
        root,
        [
            {
                "relpath": "multi.jpg",
                "shapes": _shapes(ca_fakes, count=2),
            },
            {"relpath": "plain.jpg"},
        ],
    )
    scanned = _scan(root)
    assert len(scanned.samples) == 3
    fallback = types.DatasetIndex(
        dataset_dir=str(root), samples=list(scanned.samples)
    )
    plan = zip_export.build_export_plan(_result(fallback), set())
    assert [entry.image_relpath for entry in plan.valid] == [
        "multi.jpg",
        "plain.jpg",
    ]
    marked_plan = zip_export.build_export_plan(
        _result(fallback), {"plain.jpg"}
    )
    assert [entry.image_relpath for entry in marked_plan.valid] == [
        "multi.jpg"
    ]
    assert [
        entry.image_relpath for entry in marked_plan.deleted
    ] == ["plain.jpg"]
    assert plan.entries[0].label_relpath == "multi.json"
    assert os.path.isfile(plan.entries[0].label_path)
    assert plan.entries[1].label_relpath == ""
    assert plan.missing_images == 0

    image_path = os.path.join(root, "multi.jpg")
    embeddings = types.EmbeddingSet(
        samples=[
            _sample(image_path, "multi.jpg", 0),
            _sample(image_path, "multi.jpg", 1),
        ],
        matrix=np.zeros((2, 4), np.float32),
    )
    plan = zip_export.build_export_plan(
        types.ClusterResult(embeddings=embeddings), set()
    )
    assert [entry.image_relpath for entry in plan.entries] == [
        "multi.jpg"
    ]
    assert plan.entries[0].label_relpath == "multi.json"


def test_export_zip_writes_valid_and_deleted_folders(
    ca_work, ca_fakes
):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(
        root, _pair_specs(ca_fakes, ["a.jpg", "sub/c.png"])
    )
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), {"a.jpg"})
    zip_path = os.path.join(ca_work, "out", "data.zip")
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    summary = zip_export.export_zip(zip_path, plan)
    assert summary.zip_path == os.path.abspath(os.path.normpath(zip_path))
    assert (summary.valid_images, summary.valid_labels) == (1, 1)
    assert (summary.deleted_images, summary.deleted_labels) == (1, 1)
    assert (summary.images, summary.labels) == (2, 2)
    expected_bytes = 0
    groups = (
        (zip_export.VALID_DIRNAME, plan.valid),
        (zip_export.DELETED_DIRNAME, plan.deleted),
    )
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == [
            "valid/sub/c.png",
            "valid/sub/c.json",
            "deleted/a.jpg",
            "deleted/a.json",
        ]
        for dirname, entries in groups:
            for entry in entries:
                prefix = dirname + "/"
                expected_bytes += os.path.getsize(entry.image_path)
                assert archive.read(
                    prefix + entry.image_relpath
                ) == _read_bytes(entry.image_path)
                if entry.label_path:
                    expected_bytes += os.path.getsize(
                        entry.label_path
                    )
                    assert archive.read(
                        prefix + entry.label_relpath
                    ) == _read_bytes(entry.label_path)
    assert summary.bytes == expected_bytes
    assert not os.path.exists(zip_path + zip_export.PART_SUFFIX)


def test_export_zip_reports_progress_for_each_image(ca_work, ca_fakes):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(
        root, _pair_specs(ca_fakes, ["a.jpg", "b.jpg", "c.jpg"])
    )
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), {"b.jpg"})
    updates = []

    def record(done, total, message):
        updates.append((done, total, message))

    zip_path = os.path.join(ca_work, "data.zip")
    summary = zip_export.export_zip(
        zip_path, plan, progress=record
    )
    assert len(updates) == plan.total == summary.images == 3
    assert summary.valid_images == 2
    assert summary.deleted_images == 1
    assert [item[0] for item in updates] == [1, 2, 3]
    assert [item[1] for item in updates] == [3, 3, 3]
    assert updates[0][2] == "打包 1/3：valid/a.jpg"
    assert updates[-1][2] == "打包 3/3：deleted/b.jpg"


def test_export_zip_cancel_keeps_part_without_final_zip(
    ca_work, ca_fakes
):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(root, _pair_specs(ca_fakes, ["a.jpg"]))
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), set())
    zip_path = os.path.join(ca_work, "data.zip")
    with pytest.raises(zip_export.ExportCancelled, match="已取消"):
        zip_export.export_zip(
            zip_path, plan, is_cancelled=lambda: True
        )
    assert not os.path.exists(zip_path)
    assert os.path.isfile(zip_path + zip_export.PART_SUFFIX)


def test_export_zip_refuses_existing_target(ca_work, ca_fakes):
    root = os.path.join(ca_work, "dataset")
    ca_fakes.make_dataset(root, _pair_specs(ca_fakes, ["a.jpg"]))
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), set())
    zip_path = os.path.join(ca_work, "data.zip")
    _write_bytes(zip_path, b"keep")
    with pytest.raises(FileExistsError):
        zip_export.export_zip(zip_path, plan)
    assert _read_bytes(zip_path) == b"keep"
    assert not os.path.exists(zip_path + zip_export.PART_SUFFIX)


def test_unique_zip_path_suffixes_and_is_inside(ca_work):
    target = os.path.join(ca_work, "out", "data.zip")
    assert zip_export.unique_zip_path(target) == os.path.abspath(
        os.path.normpath(target)
    )
    _write_bytes(target + zip_export.PART_SUFFIX, b"x")
    second = os.path.join(ca_work, "out", "data_2.zip")
    assert zip_export.unique_zip_path(target) == os.path.abspath(
        os.path.normpath(second)
    )
    _write_bytes(target, b"x")
    _write_bytes(second, b"x")
    third = os.path.join(ca_work, "out", "data_3.zip")
    assert zip_export.unique_zip_path(target) == os.path.abspath(
        os.path.normpath(third)
    )

    sub = os.path.join(ca_work, "out")
    other = os.path.join(ca_work, "other")
    assert zip_export.is_inside(sub, ca_work)
    assert zip_export.is_inside(ca_work, ca_work)
    assert zip_export.is_inside(os.path.join(sub, "x.zip"), sub)
    assert zip_export.is_inside(
        os.path.join(ca_work, "a", "..", "b"), ca_work
    )
    assert not zip_export.is_inside(ca_work, sub)
    assert not zip_export.is_inside(sub, other)


def test_default_zip_name_format_and_unicode_round_trip(
    ca_work, ca_fakes
):
    assert zip_export.default_zip_name("", FIXED_NOW) == (
        "dataset_export_{}.zip".format(STAMP)
    )
    root = os.path.join(ca_work, "数据集 样本")
    ca_fakes.make_dataset(
        root,
        [
            {
                "relpath": "子目录/图片 1.jpg",
                "shapes": _shapes(ca_fakes),
            }
        ],
    )
    name = zip_export.default_zip_name(root, FIXED_NOW)
    assert name == "数据集 样本_export_{}.zip".format(STAMP)
    assert zip_export.default_zip_name(root + os.sep, FIXED_NOW) == name
    out_dir = os.path.join(ca_work, "导出 结果")
    os.makedirs(out_dir, exist_ok=True)
    zip_path = zip_export.unique_zip_path(os.path.join(out_dir, name))
    index = _scan(root)
    plan = zip_export.build_export_plan(_result(index), set())
    summary = zip_export.export_zip(zip_path, plan)
    assert summary.zip_path == os.path.abspath(os.path.normpath(zip_path))
    assert os.path.isfile(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    assert "valid/子目录/图片 1.jpg" in names
    assert "valid/子目录/图片 1.json" in names
