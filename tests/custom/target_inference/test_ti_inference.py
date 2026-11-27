"""Inference threshold and category filter tests."""

import os.path as osp

import pytest

from anylabeling.custom.target_inference import (
    config,
    inference,
)
from anylabeling.custom.target_inference.types import ImageItem

from _fakes import FakeRunner, FakeShape, make_dataset


def _items(root):
    return [
        ImageItem(
            relpath=name,
            image_path=osp.join(root, name),
            width=80,
            height=60,
        )
        for name in ("a.jpg", "b.jpg")
    ]


def _runner():
    return FakeRunner(
        {
            "a.jpg": [
                FakeShape("scratch", 0.91, [(5, 5), (25, 20)]),
                FakeShape("dent", 0.95, [(5, 5), (25, 20)]),
                FakeShape("scratch", 0.50, [(1, 1), (10, 10)]),
                FakeShape("scratch", 0.20, [(1, 1), (10, 10)]),
            ],
            "b.jpg": [
                FakeShape("dent", 0.80, [(1, 1), (10, 10)]),
            ],
        }
    )


def test_threshold_is_inclusive_and_categories_filter(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    runner = _runner()

    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(
        mv, "build_runner_pool", lambda *args, **kwargs: [runner]
    )
    result = inference.run_inference(
        "model.onnx",
        ["scratch", "dent"],
        _items(root),
        0.5,
        {"scratch"},
        workers=1,
    )
    assert list(result.predictions) == ["a.jpg"]
    assert [item.score for item in result.predictions["a.jpg"]] == [
        0.91,
        0.50,
    ]
    assert result.predictions["a.jpg"][1].score == 0.5
    assert all(
        item.label == "scratch" for item in result.predictions["a.jpg"]
    )


def test_gpu_uses_one_runner(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    runner = _runner()
    captured = {}

    def _build(_model, _classes, workers, **_kwargs):
        captured["workers"] = workers
        return [runner]

    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(mv, "build_runner_pool", _build)
    monkeypatch.setattr(inference, "_preferred_device", lambda: "gpu")
    result = inference.run_inference(
        "model.onnx",
        ["scratch"],
        _items(root),
        0.5,
        {"scratch"},
        workers=4,
    )
    assert captured["workers"] == 1
    assert result.device == "gpu"
    assert result.model_info["device"] == "gpu"


def test_cpu_keeps_requested_workers(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    runner = _runner()
    captured = {}

    def _build(_model, _classes, workers, **_kwargs):
        captured["workers"] = workers
        return [runner]

    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(mv, "build_runner_pool", _build)
    monkeypatch.setattr(inference, "_preferred_device", lambda: "cpu")
    result = inference.run_inference(
        "model.onnx",
        ["scratch"],
        _items(root),
        0.5,
        {"scratch"},
        workers=2,
    )
    assert captured["workers"] == 2
    assert result.device == "cpu"


def test_unselected_class_is_dropped(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    runner = _runner()
    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(
        mv, "build_runner_pool", lambda *args, **kwargs: [runner]
    )
    result = inference.run_inference(
        "model.onnx",
        ["scratch", "dent"],
        _items(root),
        0.5,
        {"dent"},
        workers=1,
    )
    assert set(result.predictions) == {"a.jpg", "b.jpg"}
    assert all(
        item.label == "dent"
        for found in result.predictions.values()
        for item in found
    )


def test_low_threshold_lowers_runner_confidence(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    runner = _runner()
    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(
        mv, "build_runner_pool", lambda *args, **kwargs: [runner]
    )
    inference.run_inference(
        "model.onnx",
        ["scratch", "dent"],
        _items(root),
        0.1,
        {"scratch"},
        workers=1,
    )
    assert runner.model.conf_thres == pytest.approx(0.1)


def test_one_failure_does_not_stop_the_others(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    runner = _runner()
    original = runner.predict

    def _predict(path):
        if osp.basename(path) == "b.jpg":
            raise RuntimeError("boom")
        return original(path)

    runner.predict = _predict
    import anylabeling.custom.model_validation.inference as mv

    monkeypatch.setattr(
        mv, "build_runner_pool", lambda *args, **kwargs: [runner]
    )
    result = inference.run_inference(
        "model.onnx",
        ["scratch", "dent"],
        _items(root),
        0.5,
        {"scratch"},
        workers=1,
    )
    assert "a.jpg" in result.predictions
    assert "b.jpg" in result.errors
    assert "boom" in result.errors["b.jpg"]


def test_empty_selection_is_rejected(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    with pytest.raises(config.TargetInferenceError):
        inference.run_inference(
            "model.onnx",
            ["scratch"],
            _items(root),
            0.5,
            set(),
        )


def test_cancel_before_inference(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    token = config.CancelToken()
    token.set()
    with pytest.raises(config.TargetInferenceCancelled):
        inference.run_inference(
            "model.onnx",
            ["scratch"],
            _items(root),
            0.5,
            {"scratch"},
            workers=1,
            cancel=token,
        )
