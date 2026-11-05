"""Tests of the dataset scan and sample indexing."""

import json
import os

import pytest
from PIL import Image

from anylabeling.custom.cluster_analysis import config, indexing, types


def _scan(ca_work, **fields):
    options = config.DatasetOptions(dataset_dir=str(ca_work), **fields)
    return indexing.scan_dataset(ca_work, options)


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _write_json(path, document):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
    return path


def _write_bytes(path, data):
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def test_natural_key_compares_numbers_numerically():
    names = ["img10.png", "img2.png", "img1.png"]
    assert sorted(names, key=indexing.natural_key) == [
        "img1.png",
        "img2.png",
        "img10.png",
    ]


def test_natural_key_is_case_insensitive():
    names = ["B.jpg", "a.jpg"]
    assert sorted(names, key=indexing.natural_key) == ["a.jpg", "B.jpg"]


def test_iter_image_relpaths_is_recursive_and_naturally_sorted(ca_work):
    for relpath in (
        "a10.jpg",
        "a1.jpg",
        "sub/a2.PNG",
        "sub/deeper/a3.bmp",
        "notes.txt",
    ):
        target = os.path.join(ca_work, relpath)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        _write_bytes(target, b"x")
    relpaths = indexing.iter_image_relpaths(ca_work)
    assert relpaths == [
        "a1.jpg",
        "a10.jpg",
        "sub/a2.PNG",
        "sub/deeper/a3.bmp",
    ]


def test_iter_image_relpaths_of_a_missing_directory(ca_work):
    missing = os.path.join(ca_work, "nope")
    assert indexing.iter_image_relpaths(missing) == []


def test_read_labelme_returns_the_document(ca_fakes, ca_work):
    path = ca_fakes.write_labelme(
        os.path.join(ca_work, "a.json"), "a.jpg", 64, 48, []
    )
    document, error = indexing.read_labelme(path)
    assert error is None
    assert document["imageWidth"] == 64


def test_read_labelme_reports_broken_files(ca_work):
    broken = _write_text(os.path.join(ca_work, "broken.json"), "{oops")
    document, error = indexing.read_labelme(broken)
    assert document is None
    assert "JSON" in error

    array = _write_text(os.path.join(ca_work, "array.json"), "[]")
    document, error = indexing.read_labelme(array)
    assert document is None
    assert "JSON 对象" in error

    document, error = indexing.read_labelme(
        os.path.join(ca_work, "missing.json")
    )
    assert document is None
    assert "不存在" in error


def test_image_with_targets_yields_only_object_samples(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "data/a.jpg",
                "shapes": [
                    ca_fakes.rect_shape("cat", 1, 2, 10, 12),
                    ca_fakes.rect_shape("dog", 20, 20, 40, 40),
                ],
            }
        ],
    )
    index = _scan(ca_work)
    assert [sample.scope for sample in index.samples] == [
        types.SCOPE_OBJECT,
        types.SCOPE_OBJECT,
    ]
    assert index.samples_for(types.SCOPE_BACKGROUND) == []
    assert index.stats.object_samples == 2
    assert index.stats.background_samples == 0
    assert index.stats.images_with_targets == 1
    assert index.stats.images_without_targets == 0
    assert index.classes == {"cat": 1, "dog": 1}

    first = index.samples[0]
    assert first.sample_id == types.make_sample_id(
        types.SCOPE_OBJECT, "data/a.jpg", 0
    )
    assert first.kind == types.KIND_TARGET
    assert first.shape_index == 0
    assert first.bbox == (1.0, 2.0, 10.0, 12.0)
    assert first.image_path == os.path.join(ca_work, "data", "a.jpg")
    assert first.width == 64
    assert first.height == 48
    assert first.group_id is None


def test_image_without_json_yields_one_background_sample(
    ca_fakes, ca_work
):
    ca_fakes.make_image_only(ca_work, "plain.jpg")
    index = _scan(ca_work)
    assert len(index.samples) == 1
    sample = index.samples[0]
    assert sample.is_background
    assert sample.kind == types.KIND_BACKGROUND
    assert sample.label == "背景"
    assert sample.shape_index == -1
    assert sample.bbox == (0.0, 0.0, 64.0, 48.0)
    assert sample.low_res is False
    assert index.stats.images_without_targets == 1
    assert index.stats.background_samples == 1
    assert index.stats.bad_json == 0


def test_empty_shapes_and_tags_yield_a_tagged_background(
    ca_fakes, ca_work
):
    ca_fakes.make_pair(
        ca_work,
        "tagged.jpg",
        [],
        tags=["", "scene", 7],
    )
    index = _scan(ca_work)
    assert len(index.samples) == 1
    sample = index.samples[0]
    assert sample.is_background
    assert sample.label == "scene"
    assert sample.tags == ("", "scene")


def test_bad_json_is_counted_and_still_yields_a_background(
    ca_fakes, ca_work
):
    ca_fakes.write_image(os.path.join(ca_work, "broken.jpg"))
    _write_text(os.path.join(ca_work, "broken.json"), "{not json")
    index = _scan(ca_work)
    assert index.stats.bad_json == 1
    assert index.stats.images == 1
    assert index.stats.background_samples == 1
    assert any("JSON" in item for item in index.warnings)


def test_json_without_shapes_list_is_bad_json(ca_fakes, ca_work):
    ca_fakes.write_image(os.path.join(ca_work, "shapes.jpg"))
    _write_json(
        os.path.join(ca_work, "shapes.json"),
        {"imageWidth": 64, "imageHeight": 48, "shapes": {}},
    )
    index = _scan(ca_work)
    assert index.stats.bad_json == 1
    assert index.stats.background_samples == 1
    assert any("shapes" in item for item in index.warnings)


def test_orphan_json_is_counted(ca_fakes, ca_work):
    ca_fakes.make_image_only(ca_work, "a.jpg")
    ca_fakes.write_labelme(
        os.path.join(ca_work, "orphan.json"), "orphan.jpg", 64, 48, []
    )
    index = _scan(ca_work)
    assert index.stats.orphan_json == 1
    assert index.stats.images == 1


def test_group_shapes_are_merged_by_default(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "grouped.jpg",
                "shapes": [
                    ca_fakes.rect_shape("cat", 1, 1, 10, 10, group_id=1),
                    ca_fakes.rect_shape(
                        "cat", 20, 20, 30, 30, group_id=1
                    ),
                    ca_fakes.rect_shape("dog", 40, 40, 50, 50),
                ],
            }
        ],
    )
    index = _scan(ca_work)
    assert len(index.samples) == 2
    merged = index.samples[0]
    assert merged.shape_type == "group"
    assert merged.group_id == 1
    assert merged.shape_index == 0
    assert merged.label == "cat"
    assert merged.bbox == (1.0, 1.0, 30.0, 30.0)
    assert index.samples[1].label == "dog"
    assert index.samples[1].shape_index == 2


def test_group_shapes_stay_separate_when_merging_is_off(
    ca_fakes, ca_work
):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "grouped.jpg",
                "shapes": [
                    ca_fakes.rect_shape("cat", 1, 1, 10, 10, group_id=1),
                    ca_fakes.rect_shape(
                        "cat", 20, 20, 30, 30, group_id=1
                    ),
                ],
            }
        ],
    )
    index = _scan(ca_work, merge_group_shapes=False)
    assert len(index.samples) == 2
    assert all(sample.shape_type == "rectangle" for sample in index.samples)
    assert [sample.shape_index for sample in index.samples] == [0, 1]


def test_max_images_limits_the_scan(ca_fakes, ca_work):
    for stem in ("a1", "a2", "a3"):
        ca_fakes.make_image_only(ca_work, stem + ".jpg")
    index = _scan(ca_work, max_images=2)
    assert index.stats.images == 2
    assert len(index.samples) == 2
    assert sorted(
        sample.image_relpath for sample in index.samples
    ) == ["a1.jpg", "a2.jpg"]


def test_max_objects_per_image_truncates_targets(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "many.jpg",
                "shapes": [
                    ca_fakes.rect_shape("cat", 1, 1, 10, 10),
                    ca_fakes.rect_shape("cat", 12, 12, 20, 20),
                    ca_fakes.rect_shape("dog", 22, 22, 30, 30),
                ],
            }
        ],
    )
    index = _scan(ca_work, max_objects_per_image=2)
    assert len(index.samples) == 2
    assert [sample.shape_index for sample in index.samples] == [0, 1]
    assert index.stats.images_without_targets == 0


def test_point_and_circle_shapes_are_supported(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "shapes.jpg",
                "size": (200, 200),
                "shapes": [
                    {
                        "label": "dot",
                        "shape_type": "point",
                        "points": [[100, 50]],
                    },
                    {
                        "label": "ring",
                        "shape_type": "circle",
                        "points": [[30, 20], [40, 20]],
                    },
                ],
            }
        ],
    )
    index = _scan(ca_work, point_half_size_px=5.0)
    assert len(index.samples) == 2
    dot = index.samples[0]
    assert dot.bbox == (95.0, 45.0, 105.0, 55.0)
    assert dot.low_res is True
    ring = index.samples[1]
    assert ring.bbox == (20.0, 10.0, 40.0, 30.0)


def test_low_res_flag_uses_the_longer_bbox_side(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "big.jpg",
                "shapes": [ca_fakes.rect_shape("big", 0, 0, 50, 40)],
            },
            {
                "relpath": "small.jpg",
                "shapes": [ca_fakes.rect_shape("tiny", 0, 0, 12, 9)],
            },
        ],
    )
    index = _scan(ca_work)
    flags = {
        sample.label: sample.low_res for sample in index.samples
    }
    assert flags == {"big": False, "tiny": True}


def test_json_size_wins_over_the_real_image_size(ca_fakes, ca_work):
    ca_fakes.write_image(
        os.path.join(ca_work, "sized.jpg"), size=(64, 48)
    )
    ca_fakes.write_labelme(
        os.path.join(ca_work, "sized.json"),
        "sized.jpg",
        100,
        50,
        [],
    )
    index = _scan(ca_work)
    sample = index.samples[0]
    assert sample.bbox == (0.0, 0.0, 100.0, 50.0)
    assert sample.width == 100
    assert sample.height == 50
    assert index.records[0].width == 100


def test_unreadable_image_is_skipped_with_a_warning(ca_work):
    _write_bytes(os.path.join(ca_work, "broken.jpg"), b"not an image")
    index = _scan(ca_work)
    assert index.samples == []
    assert index.stats.images == 1
    assert index.stats.background_samples == 0
    assert index.stats.images_without_targets == 0
    assert any("无法打开" in item for item in index.warnings)


def test_exif_orientation_is_reported(ca_work):
    path = os.path.join(ca_work, "rotated.jpg")
    image = Image.new("RGB", (64, 48), (10, 20, 30))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    index = _scan(ca_work)
    assert len(index.samples) == 1
    assert any("EXIF" in item for item in index.warnings)


def test_invalid_shapes_are_counted(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "mixed.jpg",
                "shapes": [
                    42,
                    {"label": "", "points": [[0, 0], [5, 5]]},
                    {"label": "x", "points": [[0, 0], [0, 0]]},
                    ca_fakes.rect_shape("ok", 1, 1, 9, 9),
                ],
            }
        ],
    )
    index = _scan(ca_work)
    assert index.stats.warned_shapes == 3
    assert len(index.samples) == 1
    assert index.samples[0].label == "ok"


def test_labels_are_stripped(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "spaces.jpg",
                "shapes": [ca_fakes.rect_shape("  cat  ", 1, 1, 9, 9)],
            }
        ],
    )
    index = _scan(ca_work)
    assert index.samples[0].label == "cat"
    assert index.classes == {"cat": 1}


def test_unicode_directory_and_image_names(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": os.path.join("数据集", "图片1.jpg"),
                "shapes": [ca_fakes.rect_shape("猫", 1, 1, 9, 9)],
            }
        ],
    )
    index = _scan(ca_work)
    sample = index.samples[0]
    assert sample.image_relpath == "数据集/图片1.jpg"
    assert sample.label == "猫"
    assert os.path.isfile(sample.image_path)


def test_cancel_stops_the_scan(ca_fakes, ca_work):
    ca_fakes.make_image_only(ca_work, "a.jpg")
    token = types.CancelToken()
    token.set()
    with pytest.raises(types.AnalysisCancelled):
        indexing.scan_dataset(
            ca_work,
            config.DatasetOptions(dataset_dir=str(ca_work)),
            cancel=token,
        )


def test_progress_is_reported_every_25_images(ca_fakes, ca_work):
    for number in range(30):
        ca_fakes.make_image_only(
            ca_work, "img_{:02d}.jpg".format(number)
        )
    progress = ca_fakes.ProgressRecorder()
    indexing.scan_dataset(
        ca_work,
        config.DatasetOptions(dataset_dir=str(ca_work)),
        progress=progress,
    )
    assert progress.updates
    assert progress.stages() == ["scan"] * len(progress.updates)
    assert [item[1] for item in progress.updates] == [25]
    assert all(item[2] == 30 for item in progress.updates)


def test_stats_and_sample_ids_are_consistent(ca_fakes, ca_work):
    ca_fakes.make_dataset(
        ca_work,
        [
            {
                "relpath": "a.jpg",
                "shapes": [
                    ca_fakes.rect_shape("cat", 1, 1, 9, 9),
                    ca_fakes.rect_shape("cat", 11, 11, 19, 19),
                ],
            },
            {"relpath": "b.jpg", "shapes": []},
            {"relpath": "c.jpg", "no_label": True},
        ],
    )
    index = _scan(ca_work)
    stats = index.stats
    assert stats.images == 3
    assert stats.labeled_images == 2
    assert stats.images_with_targets == 1
    assert stats.images_without_targets == 2
    assert stats.object_samples == 2
    assert stats.background_samples == 2
    assert stats.total_samples == 4
    assert len(index.samples) == 4
    assert len(index.records) == 3
    ids = [sample.sample_id for sample in index.samples]
    assert len(set(ids)) == len(ids)
    assert index.classes == {"cat": 2, "背景": 2}


def test_scanning_a_missing_directory_returns_an_empty_index(ca_work):
    missing = os.path.join(ca_work, "missing")
    index = indexing.scan_dataset(
        missing, config.DatasetOptions(dataset_dir=missing)
    )
    assert index.samples == []
    assert index.stats.images == 0
    assert index.stats.orphan_json == 0
