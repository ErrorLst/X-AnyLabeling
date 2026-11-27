"""Pipeline orchestration tests."""

import os.path as osp

import pytest

from anylabeling.custom.target_inference import (
    config,
    workers,
)
from anylabeling.custom.target_inference.types import (
    ExportResult,
    ImageItem,
    ImageScan,
    InferenceResult,
    Prediction,
)


def _classes(tmp_path):
    path = tmp_path / "class.txt"
    path.write_text("scratch\ndent\n", encoding="utf-8")
    return str(path)


def _scan():
    return ImageScan(
        root="data",
        items=[ImageItem("a.jpg", "a.jpg", 80, 60)],
    )


def _prediction():
    return Prediction("scratch", 0.9, [(1, 1), (5, 5)], (1, 1, 5, 5))


def _patch_common(monkeypatch, scan=None, result=None, captured=None):
    captured = captured if captured is not None else {}
    monkeypatch.setattr(
        workers.model,
        "validate_model",
        lambda *_args, **_kwargs: {"task": "detect", "warnings": []},
    )

    def _scan_mock(_root, file_pattern="", **_kwargs):
        captured["file_pattern"] = file_pattern
        return scan or _scan()

    monkeypatch.setattr(workers.dataset, "scan_images", _scan_mock)

    def _infer(*_args, **kwargs):
        captured["selected"] = _args[4] if len(_args) > 4 else None
        return result or InferenceResult(
            predictions={"a.jpg": [_prediction()]},
            task="detect",
            inferred=1,
        )

    monkeypatch.setattr(workers.inference, "run_inference", _infer)

    def _export(*_args, **kwargs):
        captured["output"] = _args[3] if len(_args) > 3 else ""
        return ExportResult("out", images=1, targets=1)

    monkeypatch.setattr(workers.exporter, "export_directory", _export)


def test_pipeline_returns_counts_and_passes_filters(
    tmp_path, monkeypatch
):
    captured = {}
    _patch_common(monkeypatch, captured=captured)
    result = workers.run_pipeline(
        "data",
        "model.onnx",
        _classes(tmp_path),
        0.5,
        ["scratch"],
        "out",
        file_pattern="^train/",
    )
    assert result["output_dir"] == "out"
    assert result["counts"]["hit_images"] == 1
    assert result["counts"]["targets"] == 1
    assert captured["file_pattern"] == "^train/"
    assert captured["selected"] == ["scratch"]


def test_no_backgrounds_is_an_error(tmp_path, monkeypatch):
    _patch_common(monkeypatch, scan=ImageScan(root="data"))
    with pytest.raises(config.TargetInferenceError):
        workers.run_pipeline(
            "data", "model.onnx", _classes(tmp_path), 0.5,
            ["scratch"], "out",
        )


def test_all_inference_errors_are_an_error(tmp_path, monkeypatch):
    _patch_common(
        monkeypatch,
        result=InferenceResult(
            errors={"a.jpg": "boom"}, task="detect", inferred=0
        ),
    )
    with pytest.raises(config.TargetInferenceError):
        workers.run_pipeline(
            "data", "model.onnx", _classes(tmp_path), 0.5,
            ["scratch"], "out",
        )


def test_partial_errors_still_export(tmp_path, monkeypatch):
    _patch_common(
        monkeypatch,
        result=InferenceResult(
            predictions={"a.jpg": [_prediction()]},
            errors={"b.jpg": "boom"},
            task="detect",
            inferred=1,
        ),
    )
    result = workers.run_pipeline(
        "data", "model.onnx", _classes(tmp_path), 0.5,
        ["scratch"], "out",
    )
    assert result["counts"]["errors"] == 1
    assert any("推理失败" in item for item in result["warnings"])


def test_empty_or_unknown_selection_is_rejected(tmp_path, monkeypatch):
    _patch_common(monkeypatch)
    with pytest.raises(config.TargetInferenceError):
        workers.run_pipeline(
            "data", "model.onnx", _classes(tmp_path), 0.5, [], "out"
        )
    with pytest.raises(config.TargetInferenceError):
        workers.run_pipeline(
            "data", "model.onnx", _classes(tmp_path), 0.5,
            ["unknown"], "out",
        )
