"""Standalone entry point of the dataset cluster analysis.

Without arguments a small window is opened (useful during development).
With `--dataset` the headless pipeline runs and writes a report; this is the
channel used by the real model end to end smoke.

Examples::

    python -m anylabeling.custom.cluster_analysis
    python -m anylabeling.custom.cluster_analysis --dataset D:/data
    python -m anylabeling.custom.cluster_analysis --dataset D:/data \
        --export D:/reports --model-file D:/models/dinov2.onnx --quiet
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import Any, List, Optional

from . import config as config_module


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the standalone entry point."""

    parser = argparse.ArgumentParser(
        prog="cluster_analysis",
        description="DINOv2 数据集聚类分析（数据体检）",
    )
    parser.add_argument("--dataset", default="", help="图片目录")
    parser.add_argument(
        "--export", default="", help="报告导出目录（默认在数据目录下）"
    )
    parser.add_argument(
        "--model",
        default=config_module.DEFAULT_VARIANT,
        choices=list(config_module.MODEL_VARIANTS),
        help="模型变体",
    )
    parser.add_argument(
        "--model-file", default="", help="本地 ONNX 模型路径"
    )
    parser.add_argument(
        "--device", default="cpu", choices=list(config_module.DEVICES)
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=224,
        choices=list(config_module.INPUT_SIZES),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--quiet", action="store_true", help="不打印进度"
    )
    return parser


def _console_progress(stage: str, done: int, total: int, message: str) -> None:
    """Print one progress line (throttled by the caller)."""

    total = max(int(total), 0)
    percent = (100.0 * done / total) if total else 0.0
    print(
        "[{}] {}/{} ({:.0f}%) {}".format(
            stage, done, total, percent, message
        )
    )


def _default_report_dir(dataset_dir: str) -> str:
    """Return the default report directory for one dataset."""

    stem = os.path.basename(os.path.normpath(dataset_dir)) or "dataset"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return os.path.join(
        config_module.cache_dir(), "reports", "{}_{}".format(stem, stamp)
    )


def run_headless(args: argparse.Namespace) -> int:
    """Run the headless pipeline and export the report."""

    from . import pipeline, report, types

    dataset_dir = os.path.abspath(os.path.expanduser(args.dataset))
    config = config_module.ClusterConfig(
        dataset=config_module.DatasetOptions(dataset_dir=dataset_dir),
        model=config_module.ModelOptions(
            variant=args.model,
            input_size=int(args.input_size),
            batch_size=int(args.batch_size),
            device=args.device,
            model_path_override=args.model_file,
        ),
    )
    problems = config_module.validate_config(config)
    if problems:
        for problem in problems:
            print("配置错误：{}".format(problem), file=sys.stderr)
        return 2
    progress = None if args.quiet else _console_progress
    try:
        result = pipeline.run_analysis(config, progress=progress)
    except types.AnalysisCancelled:
        print("已取消", file=sys.stderr)
        return 130
    except types.ClusterError as error:
        print("分析失败：{}".format(error), file=sys.stderr)
        return 1
    out_dir = args.export or _default_report_dir(dataset_dir)
    exported = report.export_result(result, out_dir)
    summary = result.summary or {}
    print("完成：样本 {} 个".format(exported.sample_rows))
    print("报告目录：{}".format(exported.out_dir))
    print(
        "健康分：{}".format(
            summary.get("health_score", "-")
        )
    )
    print(
        "簇数：{} / 重复组：{} / 问题样本：{}".format(
            exported.cluster_rows,
            exported.duplicate_groups,
            exported.issue_rows,
        )
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point: headless with --dataset, window otherwise."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dataset:
        return run_headless(args)
    from PyQt6 import QtWidgets

    from .ui.dialog import ClusterAnalysisDialog

    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1])
    dialog = ClusterAnalysisDialog(None)
    dialog.show()
    if owns_app:
        return int(app.exec())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
