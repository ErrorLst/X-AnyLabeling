"""Standalone ONNX validation tests."""

import os.path as osp

import pytest

import anylabeling.custom.model_validation.onnx_meta as onnx_meta
from anylabeling.custom.target_inference import config, model


def _model_file(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"fake")
    return str(path)


def _patch(monkeypatch, metadata=None, info=None):
    metadata = metadata or {
        "task": "detect",
        "imgsz": "[640, 640]",
        "names": "{0: 'scratch'}",
        "stride": "32",
        "dynamic": "False",
    }
    info = info or {
        "task": "detect",
        "names": ["scratch"],
        "classes_count_match": True,
        "classes_name_diff": [],
        "warnings": [],
    }
    monkeypatch.setattr(
        onnx_meta, "read_onnx_metadata", lambda _path: dict(metadata)
    )
    monkeypatch.setattr(
        onnx_meta, "validate_meta", lambda *_args, **_kwargs: dict(info)
    )


def test_accepts_detect_and_segment(tmp_path, monkeypatch):
    _patch(monkeypatch)
    result = model.validate_model(_model_file(tmp_path), ["scratch"])
    assert result["task"] == "detect"
    _patch(
        monkeypatch,
        info={
            "task": "segment",
            "names": ["scratch"],
            "classes_count_match": True,
            "classes_name_diff": [],
            "warnings": [],
        },
    )
    assert model.validate_model(_model_file(tmp_path), ["scratch"])[
        "task"
    ] == "segment"


def test_rejects_non_onnx_and_missing(tmp_path):
    with pytest.raises(config.TargetInferenceError):
        model.validate_model(str(tmp_path / "a.pt"), ["scratch"])
    with pytest.raises(config.TargetInferenceError):
        model.validate_model(str(tmp_path / "missing.onnx"), ["scratch"])


def test_rejects_dynamic_model(tmp_path, monkeypatch):
    _patch(monkeypatch, metadata={"dynamic": "True"})
    with pytest.raises(config.TargetInferenceError):
        model.validate_model(_model_file(tmp_path), ["scratch"])


def test_rejects_class_count_mismatch(tmp_path, monkeypatch):
    _patch(
        monkeypatch,
        info={
            "task": "detect",
            "names": ["a", "b"],
            "classes_count_match": False,
            "classes_name_diff": [],
            "warnings": [],
        },
    )
    with pytest.raises(config.TargetInferenceError):
        model.validate_model(_model_file(tmp_path), ["scratch"])


def test_rejects_unsupported_task(tmp_path, monkeypatch):
    _patch(
        monkeypatch,
        info={
            "task": "obb",
            "names": ["scratch"],
            "classes_count_match": True,
            "classes_name_diff": [],
            "warnings": [],
        },
    )
    with pytest.raises(config.TargetInferenceError):
        model.validate_model(_model_file(tmp_path), ["scratch"])


def test_name_diff_becomes_warning(tmp_path, monkeypatch):
    _patch(
        monkeypatch,
        info={
            "task": "detect",
            "names": ["class_0"],
            "classes_count_match": True,
            "classes_name_diff": ["0"],
            "warnings": [],
        },
    )
    result = model.validate_model(_model_file(tmp_path), ["scratch"])
    assert any("class.txt" in item for item in result["warnings"])
