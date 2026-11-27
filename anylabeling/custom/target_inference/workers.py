"""Pipeline and Qt worker of the target inference tool."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt6 import QtCore

from . import config, dataset, exporter, inference, model


def run_pipeline(
    dataset_dir: str,
    model_path: str,
    class_file: str,
    threshold: float,
    selected_classes: Any,
    output_dir: str,
    file_pattern: str = "",
    progress=None,
    cancel=None,
) -> Dict[str, Any]:
    """Validate, scan, infer and export in one call."""

    classes = config.load_classes_file(class_file)
    selected = [
        name for name in classes if name in set(selected_classes or [])
    ]
    if not selected:
        raise config.TargetInferenceError("至少选择一个分类")
    unknown = set(selected_classes or []) - set(classes)
    if unknown:
        raise config.TargetInferenceError(
            "分类不在 class.txt：%s" % "，".join(sorted(unknown))
        )
    info = model.validate_model(model_path, classes)
    if cancel is not None:
        cancel.check()
    scan = dataset.scan_images(
        dataset_dir,
        file_pattern=file_pattern,
        workers=config.DEFAULT_SCAN_WORKERS,
        progress=progress,
        cancel=cancel,
    )
    if not scan.items:
        raise config.TargetInferenceError(
            "没有可推理的图片（匹配 %d 张，全部跳过）" % scan.total
        )
    result = inference.run_inference(
        model_path,
        classes,
        scan.items,
        threshold,
        selected,
        workers=config.DEFAULT_WORKERS,
        task=str(info.get("task") or ""),
        progress=progress,
        cancel=cancel,
    )
    warnings = list(info.get("warnings") or []) + list(scan.warnings)
    if result.errors:
        warnings.append(
            "%d 张图片推理失败，已跳过" % len(result.errors)
        )
        if not result.predictions:
            detail = "；".join(
                "%s: %s" % item
                for item in list(result.errors.items())[:5]
            )
            raise config.TargetInferenceError(
                "所有图片推理失败：%s" % detail
            )
    export = exporter.export_directory(
        dataset_dir,
        {item.relpath: item for item in scan.items},
        result.predictions,
        output_dir,
        str(info.get("task") or ""),
        float(threshold),
        selected,
        warnings=warnings,
        progress=progress,
        cancel=cancel,
    )
    all_warnings = list(dict.fromkeys(
        warnings + list(export.warnings or [])
    ))
    return {
        "output_dir": export.output_dir,
        "file_pattern": str(file_pattern or ""),
        "task": str(info.get("task") or ""),
        "device": str(result.device or "cpu"),
        "workers": int(result.workers),
        "intra_op_threads": int(result.intra_op_threads),
        "classes": classes,
        "selected_classes": selected,
        "counts": {
            "total": scan.total,
            "skipped": scan.skipped,
            "inferred": result.inferred,
            "hit_images": result.hit_images,
            "targets": export.targets,
            "exported_images": export.images,
            "errors": len(result.errors),
        },
        "warnings": all_warnings,
        "errors": dict(result.errors),
        "model_info": dict(result.model_info or {}),
    }


class RunWorker(QtCore.QThread):
    """Run the whole pipeline off the UI thread."""

    progress = QtCore.pyqtSignal(str, int, int, str)
    finished_ok = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()

    def __init__(
        self,
        dataset_dir: str,
        model_path: str,
        class_file: str,
        threshold: float,
        selected_classes: Any,
        output_dir: str,
        file_pattern: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.dataset_dir = dataset_dir
        self.model_path = model_path
        self.class_file = class_file
        self.threshold = float(threshold)
        self.selected_classes = list(selected_classes or [])
        self.output_dir = output_dir
        self.file_pattern = str(file_pattern or "")
        self.cancel_token = config.CancelToken()

    def cancel(self) -> None:
        self.cancel_token.set()

    def _emit_progress(
        self, stage: str, done: int, total: int, message: str
    ) -> None:
        self.progress.emit(
            str(stage), int(done), int(total), str(message)
        )

    def run(self) -> None:
        try:
            result = run_pipeline(
                self.dataset_dir,
                self.model_path,
                self.class_file,
                self.threshold,
                self.selected_classes,
                self.output_dir,
                file_pattern=self.file_pattern,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            self.finished_ok.emit(result)
        except config.TargetInferenceCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))