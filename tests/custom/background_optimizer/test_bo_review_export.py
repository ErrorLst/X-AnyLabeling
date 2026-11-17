"""Staging review parsing and round N export."""

import json
import os
import os.path as osp

from anylabeling.custom.background_optimizer import config, exporter, review, staging
from anylabeling.custom.background_optimizer import project as project_module
from anylabeling.custom.background_optimizer.types import Prediction

from _fakes import make_dataset, write_classes


def _make_project(bo_work):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
    )
    exporter.export_round0(project)
    return project


def test_staging_parse_keeps_and_deletes(bo_work):
    project = _make_project(bo_work)
    items = review.pool_items(project)
    item = items["c.jpg"]
    prediction = Prediction(
        "c.jpg#p0", "scratch", 0.9, [(5, 5), (25, 20)], (5, 5, 25, 20)
    )
    staging.ensure_staging(project, 1, item, [prediction])
    doc = staging.read_staging_doc(project, 1, "c.jpg")
    assert not staging.staging_has_changes([prediction], doc)
    parsed = staging.parse_staging([prediction], doc)
    assert len(parsed["missed_shapes"]) == 1
    assert parsed["fp_pred_ids"] == []
    staging.write_all_fp(project, 1, item, [prediction])
    doc = staging.read_staging_doc(project, 1, "c.jpg")
    assert staging.staging_has_changes([prediction], doc)
    parsed = staging.parse_staging([prediction], doc)
    assert parsed["missed_shapes"] == []
    assert parsed["fp_pred_ids"] == ["c.jpg#p0"]


def test_round_export_includes_labeled_and_selected(bo_work):
    project = _make_project(bo_work)
    items = review.pool_items(project)
    store = review.ReviewStore(project, 1)
    pred_c = Prediction(
        "c.jpg#p0", "scratch", 0.9, [(5, 5), (25, 20)], (5, 5, 25, 20)
    )
    pred_d = Prediction(
        "d.jpg#p0", "scratch", 0.8, [(2, 2), (20, 20)], (2, 2, 20, 20)
    )
    store.ensure_image("c.jpg", [pred_c])
    store.ensure_image("d.jpg", [pred_d])
    store.set_all_fp("c.jpg")
    store.set_selected("c.jpg", True)
    store.set_excluded("d.jpg", True)
    store.save()
    result = exporter.export_mining_round(project, 1, store.data.images)
    target = result["export_dir"]
    files = sorted(
        str(path.relative_to(target))
        for path in __import__("pathlib").Path(target).rglob("*")
        if path.is_file()
    )
    assert "a.jpg" in files
    assert "a.txt" in files
    assert "c.jpg" in files
    assert "c.txt" in files
    assert "d.jpg" not in files
    assert os.path.getsize(osp.join(target, "c.txt")) == 0
    registry = json.load(
        open(osp.join(project.root, "backgrounds.json"), encoding="utf-8")
    )["images"]
    assert registry["c.jpg"]["status"] == "selected"
    assert registry["d.jpg"]["status"] == "excluded"
