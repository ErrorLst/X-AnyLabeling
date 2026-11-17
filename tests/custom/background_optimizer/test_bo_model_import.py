"""ONNX model import validation tests (no real ONNX needed)."""

import os
import os.path as osp

import pytest

from anylabeling.custom.background_optimizer import config, model_store
from anylabeling.custom.background_optimizer import project as project_module

from _fakes import make_dataset, write_classes


class _Project:
    task = config.TASK_HBB
    classes = ["scratch"]
    data = {"latest_export_round": 0}
    root = ""

    def model_dir(self, model_id):
        return osp.join(self.root, "models", model_id)

    def model_path(self, model_id):
        return osp.join(self.model_dir(model_id), "model.onnx")

    def save(self):
        pass


def test_pt_is_rejected(bo_work):
    path = osp.join(bo_work, "best.pt")
    open(path, "wb").close()
    with pytest.raises(config.ProjectError):
        model_store.validate_model(_Project(), path)


def test_task_mismatch_is_rejected(bo_work, monkeypatch):
    path = osp.join(bo_work, "model.onnx")
    open(path, "wb").close()
    import anylabeling.custom.model_validation.onnx_meta as meta

    monkeypatch.setattr(
        meta,
        "read_onnx_metadata",
        lambda _path: {"task": "segment", "imgsz": "[640, 640]",
                       "names": "{0: 'scratch'}"},
    )
    monkeypatch.setattr(
        meta,
        "validate_meta",
        lambda metadata, shape, classes: {
            "task": "segment",
            "names": ["scratch"],
            "classes_count_match": True,
            "classes_name_diff": [],
            "warnings": [],
            "imgsz_meta": [640, 640],
            "imgsz_session": None,
            "stride": 32,
        },
    )
    with pytest.raises(config.ProjectError):
        model_store.validate_model(_Project(), path)


def test_import_copies_model_and_sets_active(bo_work, monkeypatch):
    root = osp.join(bo_work, "proj")
    os.makedirs(osp.join(root, "models"))
    project = _Project()
    project.root = root
    source = osp.join(bo_work, "model.onnx")
    open(source, "wb").close()
    monkeypatch.setattr(
        model_store,
        "validate_model",
        lambda _project, _path: {
            "sha256": "a" * 64,
            "task": "detect",
            "names": ["scratch"],
            "imgsz": [640, 640],
            "input_shape": [1, 3, 640, 640],
            "stride": 32,
            "warnings": [],
        },
    )
    entry = model_store.import_model(project, source)
    assert entry["task"] == "detect"
    assert osp.isfile(project.model_path(entry["id"]))
    assert project.data["models"]
    assert project.data["active_model_id"] == entry["id"]
