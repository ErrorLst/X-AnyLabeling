"""Tests of the train/val split exporter."""

import dataclasses
import datetime
import hashlib
import os
import tempfile
import zipfile

import pytest
import yaml

from anylabeling.custom.cluster_analysis import (
    config,
    indexing,
    split_export,
    types,
    zip_export,
)

FIXED_NOW = datetime.datetime(2026, 11, 3, 11, 30, 0)
STAMP = "20261103_113000"


def _make_index(ca_work, ca_fakes, specs, name="dataset"):
    root = os.path.join(ca_work, name)
    ca_fakes.make_dataset(root, specs)
    options = config.DatasetOptions(dataset_dir=str(root))
    index = indexing.scan_dataset(root, options)
    return root, index


def _object_samples(index):
    grouped = {}
    for sample in index.samples:
        if sample.scope != types.SCOPE_OBJECT:
            continue
        grouped.setdefault(sample.image_relpath, []).append(sample)
    return grouped


def _background_samples(index):
    grouped = {}
    for sample in index.samples:
        if sample.scope != types.SCOPE_BACKGROUND:
            continue
        grouped.setdefault(sample.image_relpath, []).append(sample)
    return grouped


def _make_result(
    index,
    root,
    clusters=None,
    groups=None,
    background_clusters=None,
    seed=7,
    max_objects=0,
):
    object_samples = _object_samples(index)
    analysis = types.AnalysisResult(scope=types.SCOPE_OBJECT)
    cluster_of = {}
    for relpath, samples in object_samples.items():
        cluster = None if clusters is None else clusters.get(relpath)
        if cluster is None:
            continue
        for sample in samples:
            cluster_of[sample.sample_id] = int(cluster)
    analysis.cluster_of = cluster_of
    duplicates = []
    for index_value, relpaths in enumerate(groups or []):
        members = []
        labels = {}
        for relpath in relpaths:
            for sample in object_samples.get(relpath, []):
                members.append(sample.sample_id)
                labels[sample.label] = labels.get(sample.label, 0) + 1
        if not members:
            continue
        duplicates.append(
            types.DuplicateGroup(
                group_id=index_value,
                scope=types.SCOPE_OBJECT,
                kind="embedding",
                members=tuple(members),
                min_sim=0.96,
                max_sim=1.0,
                labels=labels,
                cross_class=len(labels) > 1,
                representative=members[0],
            )
        )
    analysis.duplicates = duplicates
    background_analysis = None
    if background_clusters is not None:
        background_analysis = types.AnalysisResult(
            scope=types.SCOPE_BACKGROUND
        )
        background_cluster_of = {}
        for relpath, samples in _background_samples(index).items():
            cluster = background_clusters.get(relpath)
            if cluster is None:
                continue
            for sample in samples:
                background_cluster_of[sample.sample_id] = int(cluster)
        background_analysis.cluster_of = background_cluster_of
    options = config.DatasetOptions(
        dataset_dir=str(root), max_objects_per_image=max_objects
    )
    run_config = config.ClusterConfig(
        dataset=options,
        analysis=config.AnalysisOptions(seed=int(seed)),
    )
    return types.ClusterResult(
        config=run_config,
        dataset=index,
        object_analysis=analysis,
        background_analysis=background_analysis,
    )


def _rect_specs(ca_fakes, relpaths, label="a", count=1):
    shapes = [
        ca_fakes.rect_shape(
            label, 4.0 + item, 4.0, 20.0 + item, 20.0
        )
        for item in range(count)
    ]
    return [
        {"relpath": relpath, "shapes": list(shapes)}
        for relpath in relpaths
    ]


def _auto_classes_file(result):
    names = sorted(
        {
            str(sample.label)
            for sample in getattr(result.dataset, "samples", ())
            if sample.scope == types.SCOPE_OBJECT
        },
        key=lambda text: (text.casefold(), text),
    )
    if not names:
        names = ["dummy"]
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    )
    try:
        handle.write(chr(10).join(names) + chr(10))
    finally:
        handle.close()
    return handle.name


def _plan(
    result,
    marked=None,
    target=0.2,
    lower=0.1,
    upper=0.3,
    seed=7,
    classes_file="",
):
    if not classes_file:
        classes_file = _auto_classes_file(result)
    options = split_export.SplitOptions(
        val_ratio=target,
        min_ratio=lower,
        max_ratio=upper,
        seed=seed,
        classes_file=classes_file,
    )
    return split_export.build_split_plan(result, marked or set(), options)


def _side(plan, relpath):
    for entry in plan.train:
        if entry.image_relpath == relpath:
            return "train"
    for entry in plan.val:
        if entry.image_relpath == relpath:
            return "val"
    return ""


def _entry(plan, relpath):
    for entry in tuple(plan.train) + tuple(plan.val):
        if entry.image_relpath == relpath:
            return entry
    return None


def _read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def _write_bytes(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def _write_classes(ca_work, text):
    path = os.path.join(ca_work, "classes.txt")
    _write_bytes(path, text.encode("utf-8"))
    return path


def test_split_keeps_duplicate_groups_and_splits_clusters(
    ca_work, ca_fakes
):
    duplicate_names = [
        "dups/g{}_c{}.jpg".format(group, item)
        for group in range(4)
        for item in range(2)
    ]
    cluster_names = [
        "clusters/c{}_{}.jpg".format(cluster, item)
        for cluster in range(4)
        for item in range(4)
    ]
    specs = _rect_specs(ca_fakes, duplicate_names, "a", 1)
    specs += _rect_specs(ca_fakes, cluster_names, "b", 1)
    specs += [
        {"relpath": "background/bg_0.jpg"},
        {"relpath": "background/bg_1.jpg"},
    ]
    root, index = _make_index(ca_work, ca_fakes, specs)
    clusters = {
        name: position // 4
        for position, name in enumerate(cluster_names)
    }
    groups = [
        duplicate_names[group * 2 : group * 2 + 2]
        for group in range(4)
    ]
    result = _make_result(index, root, clusters, groups)
    plan = _plan(result)
    assert plan.train_count == 20
    assert plan.val_count == 6
    assert plan.val_ratio == pytest.approx(6 / 26)
    assert plan.classes == (
        "a",
        "b",
    )
    for group in groups:
        sides = {_side(plan, relpath) for relpath in group}
        assert len(sides) == 1
        assert "" not in sides
    for cluster in range(4):
        sides = {
            _side(plan, name)
            for name in cluster_names
            if name.startswith("clusters/c{}_".format(cluster))
        }
        assert sides == {"train", "val"}
    assert _entry(plan, "background/bg_0.jpg").labels == ()
    assert _entry(plan, "background/bg_1.jpg").labels == ()
    assert plan.stats.duplicate_groups == 4
    assert plan.stats.multi_clusters == 4
    assert plan.stats.background_images == 2
    assert plan.stats.deferred_images == 2
    assert plan.train_boxes + plan.val_boxes == 24


def test_single_duplicate_group_is_refused(ca_work, ca_fakes):
    names = ["dups/a.jpg", "dups/b.jpg", "other/c.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    result = _make_result(
        index, root, {name: 0 for name in names}, [names[:2]]
    )
    with pytest.raises(
        split_export.SplitRefused, match="只有 1 个重复组"
    ):
        _plan(result, target=0.5, lower=0.3, upper=0.7)


def test_no_duplicate_groups_splits_by_clusters(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg", "c0/c.jpg",
             "c1/d.jpg", "c1/e.jpg", "c1/f.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    clusters = {name: 0 if name.startswith("c0/") else 1 for name in names}
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.3, lower=0.2, upper=0.5)
    assert plan.stats.duplicate_groups == 0
    assert plan.val_count >= 2
    for prefix in ("c0/", "c1/"):
        sides = {
            _side(plan, name) for name in names if name.startswith(prefix)
        }
        assert sides == {"train", "val"}


def test_singleton_clusters_are_placed_last(ca_work, ca_fakes):
    names = ["multi/a.jpg", "multi/b.jpg", "multi/c.jpg", "multi/d.jpg"]
    names += ["single/{}.jpg".format(item) for item in range(4)]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    clusters = {name: 0 for name in names[:4]}
    clusters.update({name: item + 1 for item, name in enumerate(names[4:])})
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    assert plan.stats.multi_clusters == 1
    assert plan.stats.singleton_clusters == 4
    assert plan.stats.deferred_images == 4
    assert plan.stats.deferred_val_images >= 1
    assert {
        _side(plan, "multi/a.jpg"),
        _side(plan, "multi/b.jpg"),
        _side(plan, "multi/c.jpg"),
        _side(plan, "multi/d.jpg"),
    } == {"train", "val"}


def test_multi_image_clusters_make_upper_bound_impossible(
    ca_work, ca_fakes
):
    names = [
        "c{}/{}.jpg".format(cluster, item)
        for cluster in range(6)
        for item in range(2)
    ]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    clusters = {name: int(name[1]) for name in names}
    result = _make_result(index, root, clusters, [])
    with pytest.raises(split_export.SplitRefused, match="无法在验证集比例"):
        _plan(result, target=0.2, lower=0.1, upper=0.3)


def test_bounds_must_contain_an_integer_count(ca_work, ca_fakes):
    names = ["a.jpg", "b.jpg", "c.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    result = _make_result(index, root, {name: 0 for name in names}, [])
    with pytest.raises(split_export.SplitRefused, match="至少需要"):
        _plan(result, target=0.34, lower=0.34, upper=0.4)


def test_repair_moves_a_group_out_of_validation(ca_work, ca_fakes):
    names = ["g{}/{}.jpg".format(group, item)
             for group in range(4) for item in range(2)]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    groups = [names[group * 2 : group * 2 + 2] for group in range(4)]
    result = _make_result(index, root, {}, groups)
    plan = _plan(result, target=0.7, lower=0.5, upper=0.7)
    assert plan.val_count == 4
    assert plan.val_ratio == pytest.approx(0.5)
    sides = {_side(plan, name) for name in names}
    assert sides == {"train", "val"}


def test_repair_moves_a_group_into_validation(ca_work, ca_fakes):
    names = ["g{}/{}.jpg".format(group, item)
             for group in range(4) for item in range(2)]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    groups = [names[group * 2 : group * 2 + 2] for group in range(4)]
    result = _make_result(index, root, {}, groups)
    plan = _plan(result, target=0.3, lower=0.3, upper=0.5)
    assert plan.val_count == 4
    assert plan.val_ratio == pytest.approx(0.5)
    for group in groups:
        assert len({_side(plan, name) for name in group}) == 1


def test_large_duplicate_group_goes_to_training(ca_work, ca_fakes):
    names = ["big/{}.jpg".format(item) for item in range(6)]
    names += ["small/{}.jpg".format(item) for item in range(2)]
    names += ["cluster/{}.jpg".format(item) for item in range(2)]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    groups = [names[:6], names[6:8]]
    clusters = {name: 0 for name in names[8:]}
    result = _make_result(index, root, clusters, groups)
    plan = _plan(result, target=0.2, lower=0.1, upper=0.3)
    assert plan.stats.duplicate_groups == 2
    for name in names[6:8]:
        assert _side(plan, name) == "val"
    for name in names[:6]:
        assert _side(plan, name) == "train"


def test_marked_images_are_excluded(ca_work, ca_fakes):
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    clusters = {name: 0 if item < 3 else 1
                for item, name in enumerate(names)}
    result = _make_result(index, root, clusters, [])
    plan = _plan(
        result,
        marked={names[0], names[3]},
        target=0.5,
        lower=0.3,
        upper=0.7,
    )
    assert _side(plan, names[0]) == ""
    assert _side(plan, names[3]) == ""
    assert plan.stats.marked_images == 2
    assert plan.total == 4


def test_marked_image_prunes_duplicate_group_to_one(
    ca_work, ca_fakes
):
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    groups = [names[0:2], names[2:4]]
    result = _make_result(index, root, {}, groups)
    with pytest.raises(split_export.SplitRefused, match="只有 1 个重复组"):
        _plan(
            result,
            marked={names[0]},
            target=0.5,
            lower=0.3,
            upper=0.7,
        )


def test_missing_image_is_skipped(ca_work, ca_fakes):
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    index.records.insert(
        1,
        types.ImageRecord(
            image_relpath="gone.jpg",
            image_path=os.path.join(root, "gone.jpg"),
            label_path=os.path.join(root, "gone.json"),
        ),
    )
    result = _make_result(index, root, {name: 0 for name in names}, [])
    plan = _plan(result, target=0.5, lower=0.2, upper=0.8)
    assert plan.total == 4
    assert plan.stats.missing_images == 1
    assert all(entry.image_relpath != "gone.jpg"
               for entry in tuple(plan.train) + tuple(plan.val))


def test_too_few_images_are_refused(ca_work, ca_fakes):
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, ["a.jpg"])
    )
    result = _make_result(index, root, {"a.jpg": 0}, [])
    with pytest.raises(split_export.SplitRefused, match="至少需要 2 张"):
        _plan(result)


def test_no_object_labels_are_refused(ca_work, ca_fakes):
    root, index = _make_index(
        ca_work, ca_fakes, [{"relpath": "a.jpg"}, {"relpath": "b.jpg"}]
    )
    result = _make_result(index, root, {}, [])
    with pytest.raises(split_export.SplitRefused, match="没有可导出"):
        _plan(result, target=0.5, lower=0.3, upper=0.7)


def test_label_rows_classes_and_background(ca_work, ca_fakes):
    root, index = _make_index(
        ca_work,
        ca_fakes,
        [
            {
                "relpath": "c0/a.jpg",
                "shapes": [
                    ca_fakes.rect_shape("cat", 0, 0, 32, 24),
                    ca_fakes.polygon_shape(
                        "dog", [[32, 0], [64, 0], [64, 24], [32, 24]]
                    ),
                ],
            },
            {"relpath": "bg.jpg"},
            {"relpath": "c0/b.jpg", "shapes": [
                ca_fakes.rect_shape("cat", 0, 0, 16, 12)
            ]},
            {"relpath": "c1/c.jpg", "shapes": [
                ca_fakes.rect_shape("cat", 0, 0, 16, 12)
            ]},
        ],
    )
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0, "c1/c.jpg": 1}
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    assert plan.classes == ("cat", "dog")
    entry = _entry(plan, "c0/a.jpg")
    assert entry is not None
    assert entry.labels == (
        "0 0.250000 0.250000 0.500000 0.500000",
        "1 0.750000 0.250000 0.500000 0.500000",
    )
    assert _entry(plan, "bg.jpg").labels == ()
    assert _entry(plan, "bg.jpg").box_count == 0


def test_invalid_boxes_are_skipped_with_a_warning(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg", "c1/c.jpg", "c1/d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    for position, sample in enumerate(index.samples):
        if sample.image_relpath == names[0]:
            index.samples[position] = dataclasses.replace(
                sample, bbox=(0.0, 0.0, 0.0, 0.0)
            )
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0,
                "c1/c.jpg": 1, "c1/d.jpg": 1}
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    entry = _entry(plan, names[0])
    assert entry is not None
    assert entry.labels == ()
    assert any("目标框" in item for item in plan.warnings)


def test_background_clusters_are_split_with_namespaced_keys(
    ca_work, ca_fakes
):
    object_names = ["obj/{}.jpg".format(item) for item in range(4)]
    background_names = [
        "bg/{}.jpg".format(item) for item in range(4)
    ]
    specs = _rect_specs(ca_fakes, object_names)
    specs += [{"relpath": name} for name in background_names]
    root, index = _make_index(ca_work, ca_fakes, specs)
    clusters = {name: 0 for name in object_names}
    background_clusters = {name: 0 for name in background_names}
    result = _make_result(
        index,
        root,
        clusters,
        [],
        background_clusters=background_clusters,
    )
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    assert plan.stats.multi_clusters == 2
    for names in (object_names, background_names):
        sides = {_side(plan, name) for name in names}
        assert sides == {"train", "val"}


def test_no_valid_box_is_refused(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg", "c1/c.jpg", "c1/d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    for position, sample in enumerate(index.samples):
        if sample.scope == types.SCOPE_OBJECT:
            index.samples[position] = dataclasses.replace(
                sample, bbox=(0.0, 0.0, 0.0, 0.0)
            )
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0,
                "c1/c.jpg": 1, "c1/d.jpg": 1}
    result = _make_result(index, root, clusters, [])
    with pytest.raises(
        split_export.SplitRefused, match="没有任何可转换"
    ):
        _plan(result, target=0.5, lower=0.3, upper=0.7)


def test_label_stem_collision_is_refused(ca_work, ca_fakes):
    specs = [
        {"relpath": "a.jpg", "shapes": [
            ca_fakes.rect_shape("cat", 0, 0, 16, 12)
        ]},
        {"relpath": "a.png", "shapes": [
            ca_fakes.rect_shape("cat", 0, 0, 16, 12)
        ]},
        {"relpath": "b.jpg", "shapes": [
            ca_fakes.rect_shape("cat", 0, 0, 16, 12)
        ]},
        {"relpath": "c.jpg", "shapes": [
            ca_fakes.rect_shape("cat", 0, 0, 16, 12)
        ]},
    ]
    root, index = _make_index(ca_work, ca_fakes, specs)
    groups = [["a.jpg", "a.png"], ["b.jpg", "c.jpg"]]
    result = _make_result(index, root, {}, groups)
    with pytest.raises(split_export.SplitRefused, match="共享标签名"):
        _plan(result, target=0.5, lower=0.2, upper=0.8)


def test_classes_file_is_required(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    result = _make_result(index, root, {name: 0 for name in names}, [])
    options = split_export.SplitOptions(
        val_ratio=0.5, min_ratio=0.3, max_ratio=0.7, seed=7
    )
    with pytest.raises(
        split_export.SplitRefused, match="请选择类别文件"
    ):
        split_export.build_split_plan(result, set(), options)


def test_classes_file_sets_ids_and_is_exported(ca_work, ca_fakes):
    specs = [
        {
            "relpath": "c0/a.jpg",
            "shapes": [
                ca_fakes.rect_shape("cat", 0, 0, 32, 24),
                ca_fakes.rect_shape("dog", 32, 0, 64, 24),
            ],
        },
        {"relpath": "c0/b.jpg", "shapes": [
            ca_fakes.rect_shape("cat", 0, 0, 16, 12)
        ]},
        {"relpath": "c1/c.jpg", "shapes": [
            ca_fakes.rect_shape("dog", 0, 0, 16, 12)
        ]},
        {"relpath": "c1/d.jpg", "shapes": [
            ca_fakes.rect_shape("cat", 0, 0, 16, 12)
        ]},
    ]
    root, index = _make_index(ca_work, ca_fakes, specs)
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0,
                "c1/c.jpg": 1, "c1/d.jpg": 1}
    result = _make_result(index, root, clusters, [])
    classes_text = "dog" + chr(10) + "cat" + chr(10) + "bird" + chr(10)
    classes_path = _write_classes(ca_work, classes_text)
    plan = _plan(
        result,
        target=0.5,
        lower=0.3,
        upper=0.7,
        classes_file=classes_path,
    )
    assert plan.classes == ("dog", "cat", "bird")
    entry = _entry(plan, "c0/a.jpg")
    assert entry is not None
    assert entry.labels[0].startswith("1 ")
    assert entry.labels[1].startswith("0 ")
    zip_path = os.path.join(ca_work, "classes.zip")
    split_export.export_split_zip(zip_path, plan)
    with zipfile.ZipFile(zip_path) as archive:
        document = yaml.safe_load(archive.read("data.yaml"))
        assert document["nc"] == 3
        assert document["names"] == {
            0: "dog", 1: "cat", 2: "bird"
        }
        assert archive.read("class.txt") == (
            "dog" + chr(10) + "cat" + chr(10) + "bird" + chr(10)
        ).encode("utf-8")


def test_classes_file_must_cover_dataset_labels(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    result = _make_result(index, root, {name: 0 for name in names}, [])
    classes_path = _write_classes(
        ca_work, "other" + chr(10)
    )
    with pytest.raises(
        split_export.SplitRefused, match="缺少数据集中的标签"
    ):
        _plan(
            result,
            target=0.5,
            lower=0.3,
            upper=0.7,
            classes_file=classes_path,
        )


@pytest.mark.parametrize(
    "text,message",
    [
        ("cat" + chr(10) + "cat" + chr(10), "重复类别"),
        ("cat" + chr(10) + chr(10), "第 2 行为空"),
    ],
)
def test_invalid_classes_file_is_refused(
    ca_work, ca_fakes, text, message
):
    names = ["c0/a.jpg", "c0/b.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    result = _make_result(index, root, {name: 0 for name in names}, [])
    classes_path = _write_classes(ca_work, text)
    with pytest.raises(split_export.SplitRefused, match=message):
        _plan(
            result,
            target=0.5,
            lower=0.3,
            upper=0.7,
            classes_file=classes_path,
        )


def test_export_zip_layout_and_yaml(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/sub/b.png", "c1/c.jpg", "bg.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names[:3])
        + [{"relpath": "bg.jpg"}]
    )
    clusters = {"c0/a.jpg": 0, "c0/sub/b.png": 0, "c1/c.jpg": 1}
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    zip_path = os.path.join(ca_work, "out", "data.zip")
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    summary = split_export.export_split_zip(zip_path, plan)
    assert summary.images == plan.total
    assert summary.boxes == plan.train_boxes + plan.val_boxes
    assert summary.class_count == len(plan.classes)
    with zipfile.ZipFile(zip_path) as archive:
        names_in_zip = archive.namelist()
        assert "data.yaml" in names_in_zip
        document = yaml.safe_load(archive.read("data.yaml"))
        assert document["train"] == "images/train"
        assert document["val"] == "images/val"
        assert document["nc"] == 1
        assert document["names"] == {0: "a"}
        assert "path" not in document
        assert archive.read("class.txt") == (
            "a" + chr(10)
        ).encode("utf-8")
        for entry in tuple(plan.train) + tuple(plan.val):
            side = "train" if entry in plan.train else "val"
            image_name = "images/{}/{}".format(
                side, entry.image_relpath
            )
            label_name = "labels/{}/{}.txt".format(
                side, os.path.splitext(entry.image_relpath)[0]
            )
            assert image_name in names_in_zip
            assert label_name in names_in_zip
            payload = archive.read(label_name).decode("utf-8")
            expected = chr(10).join(entry.labels)
            if expected:
                expected += chr(10)
            assert payload == expected
        bg_side = _side(plan, "bg.jpg")
        assert "labels/{}/bg.txt".format(bg_side) in names_in_zip
    assert not os.path.exists(zip_path + zip_export.PART_SUFFIX)


def test_export_cancel_keeps_part(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg", "c1/c.jpg", "c1/d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0,
                "c1/c.jpg": 1, "c1/d.jpg": 1}
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    zip_path = os.path.join(ca_work, "data.zip")
    with pytest.raises(split_export.SplitCancelled, match="已取消"):
        split_export.export_split_zip(
            zip_path, plan, is_cancelled=lambda: True
        )
    assert not os.path.exists(zip_path)
    assert os.path.isfile(zip_path + zip_export.PART_SUFFIX)


def test_export_refuses_existing_target(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    result = _make_result(index, root, {name: 0 for name in names}, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    zip_path = os.path.join(ca_work, "data.zip")
    _write_bytes(zip_path, b"keep")
    with pytest.raises(FileExistsError):
        split_export.export_split_zip(zip_path, plan)
    assert _read_bytes(zip_path) == b"keep"


def test_default_split_name_and_determinism(ca_work, ca_fakes):
    assert split_export.default_split_name("", FIXED_NOW) == (
        "dataset_yolo_split_{}.zip".format(STAMP)
    )
    root_name = "数据集 样本"
    assert split_export.default_split_name(
        "/tmp/" + root_name, FIXED_NOW
    ) == "{}_yolo_split_{}.zip".format(root_name, STAMP)
    names = ["c0/a.jpg", "c0/b.jpg", "c1/c.jpg", "c1/d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0,
                "c1/c.jpg": 1, "c1/d.jpg": 1}
    result = _make_result(index, root, clusters, [])
    first = _plan(
        result, target=0.5, lower=0.3, upper=0.7, seed=3
    )
    second = _plan(
        result, target=0.5, lower=0.3, upper=0.7, seed=3
    )
    assert [(e.image_relpath, e.labels) for e in first.train] == [
        (e.image_relpath, e.labels) for e in second.train
    ]
    assert [(e.image_relpath, e.labels) for e in first.val] == [
        (e.image_relpath, e.labels) for e in second.val
    ]


def test_max_objects_warning(ca_work, ca_fakes):
    root, index = _make_index(
        ca_work,
        ca_fakes,
        _rect_specs(ca_fakes, ["c0/a.jpg", "c0/b.jpg"], count=2),
    )
    result = _make_result(
        index,
        root,
        {"c0/a.jpg": 0, "c0/b.jpg": 0},
        [],
        max_objects=1,
    )
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    assert any("每图最大目标数" in item for item in plan.warnings)


def test_export_does_not_modify_the_dataset(ca_work, ca_fakes):
    names = ["c0/a.jpg", "c0/b.jpg", "c1/c.jpg", "c1/d.jpg"]
    root, index = _make_index(
        ca_work, ca_fakes, _rect_specs(ca_fakes, names)
    )
    before = {}
    for current, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(current, name)
            before[path] = hashlib.sha1(_read_bytes(path)).hexdigest()
    clusters = {"c0/a.jpg": 0, "c0/b.jpg": 0,
                "c1/c.jpg": 1, "c1/d.jpg": 1}
    result = _make_result(index, root, clusters, [])
    plan = _plan(result, target=0.5, lower=0.3, upper=0.7)
    zip_path = os.path.join(ca_work, "out", "data.zip")
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    split_export.export_split_zip(zip_path, plan)
    after = {}
    for current, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(current, name)
            after[path] = hashlib.sha1(_read_bytes(path)).hexdigest()
    assert before == after
