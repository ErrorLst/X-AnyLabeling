"""SEG project export tests."""

import json
import os
import os.path as osp

from anylabeling.custom.background_optimizer import config, exporter
from anylabeling.custom.background_optimizer import project as project_module

from _fakes import make_dataset, write_classes


def test_seg_round0_export_uses_polygon_rows(bo_work):
    source = make_dataset(osp.join(bo_work, "src"), task=config.TASK_SEG)
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_SEG
    )
    result = exporter.export_round0(project)
    target = result["export_dir"]
    rect = open(osp.join(target, "a.txt"), encoding="utf-8").read().strip()
    poly = open(osp.join(target, "b.txt"), encoding="utf-8").read().strip()
    assert len(rect.split()) == 9
    assert len(poly.split()) == 7
    payload = json.load(open(osp.join(target, "export.json"), encoding="utf-8"))
    assert payload["task"] == config.TASK_SEG
    assert payload["backgrounds"] == 0
