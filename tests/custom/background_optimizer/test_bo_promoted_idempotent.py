"""Promoted label write-back must be idempotent across retries."""

import json
import os.path as osp

from anylabeling.custom.background_optimizer import config, exporter, review
from anylabeling.custom.background_optimizer import project as project_module
from anylabeling.custom.background_optimizer.types import Prediction

from _fakes import make_dataset, write_classes


def _missed_shape():
    return {
        "label": "scratch",
        "points": [[2, 2], [20, 20]],
        "shape_type": "rectangle",
        "description": config.MISSED_DESCRIPTION,
        "flags": {},
    }


def test_retried_export_does_not_duplicate_missed_labels(bo_work):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
    )
    exporter.export_round0(project)
    pred = Prediction(
        "d.jpg#p0", "scratch", 0.8, [(2, 2), (20, 20)], (2, 2, 20, 20)
    )
    store = review.ReviewStore(project, 1)
    image = store.ensure_image("d.jpg", [pred])
    image.missed_shapes = [_missed_shape()]
    image.fp_pred_ids = []
    image.reviewed = True
    store.save()
    exporter.export_mining_round(project, 1, store.data.images)
    label_path = osp.join(project.dataset_dir, "d.json")
    doc = json.load(open(label_path, encoding="utf-8"))
    assert len(doc["shapes"]) == 1
    # A retry (new round target) must replace, not append, the missed shape.
    exporter.export_mining_round(project, 2, store.data.images)
    doc = json.load(open(label_path, encoding="utf-8"))
    assert len(doc["shapes"]) == 1
