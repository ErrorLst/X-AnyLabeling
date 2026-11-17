"""Project creation, round 0 export and mixed directory tests."""

import json
import os
import os.path as osp

from anylabeling.custom.background_optimizer import config, dataset, exporter
from anylabeling.custom.background_optimizer import project as project_module
from anylabeling.custom.background_optimizer.registry import BackgroundRegistry

from _fakes import make_dataset, write_classes


def test_create_project_copies_dataset_and_builds_pool(bo_work):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
    )
    assert osp.isdir(project.dataset_dir)
    assert osp.isfile(project.class_file)
    assert project.task == config.TASK_HBB
    registry = BackgroundRegistry(project.root).load()
    assert registry.pool() == ["c.jpg", "d.jpg"]
    assert len(dataset.iter_image_relpaths(project.dataset_dir)) == 4


def test_round0_export_is_pure_defect_mixed_directory(bo_work):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
    )
    result = exporter.export_round0(project)
    target = result["export_dir"]
    assert osp.isdir(target)
    assert osp.isfile(osp.join(target, "a.jpg"))
    assert osp.isfile(osp.join(target, "a.txt"))
    assert osp.isfile(osp.join(target, "b.txt"))
    assert not osp.exists(osp.join(target, "c.jpg"))
    assert not osp.exists(osp.join(target, "c.txt"))
    assert not osp.exists(osp.join(target, "images"))
    assert not osp.exists(osp.join(target, "labels"))
    assert not osp.exists(osp.join(target, "data.yaml"))
    assert open(osp.join(target, "a.txt"), encoding="utf-8").read()
    assert os.path.getsize(osp.join(target, "class.txt")) > 0
    payload = json.load(open(osp.join(target, "export.json"), encoding="utf-8"))
    assert payload["round_id"] == 0
    assert payload["backgrounds"] == 0
    project = project_module.Project.open(project.root)
    assert project.status == config.STATUS_AWAITING_MODEL
    assert project.data["latest_export_round"] == 0


def test_missing_class_blocks_project_creation(bo_work):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"), ("other",))
    try:
        project_module.Project.create(
            osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
        )
    except config.ProjectError as error:
        assert "class.txt" in str(error)
    else:
        raise AssertionError("expected ProjectError")
