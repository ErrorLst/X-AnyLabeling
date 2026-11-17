"""Background inference conversion tests with a fake ONNX runner."""

import os
import os.path as osp
from pathlib import Path

from anylabeling.custom.background_optimizer import config, inference, review
from anylabeling.custom.background_optimizer import project as project_module

from _fakes import FakeRunner, FakeShape, make_dataset, write_classes


def _activate_fake_model(project):
    model_dir = Path(project.model_dir("fake"))
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.onnx").write_bytes(b"fake")
    project.data["models"] = [
        {
            "id": "fake",
            "dir": str(model_dir),
            "path": str(model_dir / "model.onnx"),
            "sha256": "f" * 64,
            "task": "detect",
            "names": ["scratch"],
            "classes": ["scratch"],
            "imgsz": [640, 640],
            "input_shape": [1, 3, 640, 640],
            "stride": 32,
            "imported_at": "x",
            "trained_on_round": 0,
            "note": "",
        }
    ]
    project.data["active_model_id"] = "fake"
    project.data["status"] = "ready"
    project.save()


def test_run_inference_converts_shapes_and_ids(bo_work, monkeypatch):
    source = make_dataset(osp.join(bo_work, "src"))
    classes = write_classes(osp.join(bo_work, "classes.txt"))
    project = project_module.Project.create(
        osp.join(bo_work, "proj"), source, classes, config.TASK_HBB
    )
    _activate_fake_model(project)
    project.settings["infer_workers"] = 1
    project.save()
    items = review.pool_items(project)
    runner = FakeRunner(
        {
            "c.jpg": [FakeShape("scratch", 0.91, [(5, 5), (25, 20)])],
            "d.jpg": [FakeShape("scratch", 0.75, [(2, 2), (20, 20)])],
        }
    )
    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(
        mv, "build_runner_pool", lambda *args, **kwargs: [runner]
    )
    result = inference.run_inference(
        project, [items["c.jpg"], items["d.jpg"]]
    )
    assert set(result["predictions"]) == {"c.jpg", "d.jpg"}
    item = result["predictions"]["c.jpg"][0]
    assert item.label == "scratch"
    assert item.pred_id == "c.jpg#p0"
    assert item.score == 0.91
    assert item.bbox == (5.0, 5.0, 25.0, 20.0)
    assert item.shape_type == "rectangle"
    assert result["predictions"]["d.jpg"][0].score == 0.75
