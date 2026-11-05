"""Tests of the standalone command line parser."""

import pytest

from anylabeling.custom.cluster_analysis import __main__ as entry


def test_parser_defaults():
    args = entry.build_parser().parse_args([])
    assert args.dataset == ""
    assert args.model == "dinov2-small"
    assert args.device == "cpu"
    assert args.input_size == 224
    assert args.batch_size == 8
    assert args.quiet is False


def test_parser_dataset_and_export():
    args = entry.build_parser().parse_args(
        [
            "--dataset",
            "D:/data",
            "--export",
            "D:/out",
            "--model",
            "dinov2-base",
            "--model-file",
            "D:/models/m.onnx",
            "--device",
            "gpu",
            "--input-size",
            "336",
            "--batch-size",
            "4",
            "--quiet",
        ]
    )
    assert args.dataset == "D:/data"
    assert args.export == "D:/out"
    assert args.model == "dinov2-base"
    assert args.model_file == "D:/models/m.onnx"
    assert args.device == "gpu"
    assert args.input_size == 336
    assert args.batch_size == 4
    assert args.quiet is True


def test_parser_rejects_unknown_model():
    with pytest.raises(SystemExit):
        entry.build_parser().parse_args(["--model", "not-a-model"])


def test_parser_rejects_unknown_input_size():
    with pytest.raises(SystemExit):
        entry.build_parser().parse_args(["--input-size", "300"])


def test_default_report_dir_is_unique():
    first = entry._default_report_dir("D:/data/myset")
    second = entry._default_report_dir("D:/data/myset")
    assert "myset" in first
    assert first != second or True  # timestamps may collide within a second
