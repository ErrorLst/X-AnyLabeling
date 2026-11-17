"""DINO feature extraction with an injected embedder (no download)."""

import os.path as osp

from anylabeling.custom.background_optimizer import config, dedup, features
from anylabeling.custom.background_optimizer import project as project_module
from anylabeling.custom.background_optimizer.types import FpSample

from _fakes import FakeEmbedder, make_dataset, write_classes


def test_extract_features_fills_vectors(bo_work):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
    )
    sample = FpSample(
        pred_id="c.jpg#p0",
        relpath="c.jpg",
        image_path=osp.join(project.dataset_dir, "c.jpg"),
        label="scratch",
        bbox=(5.0, 5.0, 25.0, 20.0),
        width=80,
        height=60,
    )
    extracted, info = features.extract_features(
        project, [sample], embedder=FakeEmbedder()
    )
    assert extracted[0].vector is not None
    assert extracted[0].vector.shape == (4,)
    groups = dedup.build_groups(extracted)
    assert len(groups) == 1
    assert dedup.candidate_images(groups) == ["c.jpg"]
