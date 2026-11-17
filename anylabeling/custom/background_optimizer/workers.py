"""Qt worker threads of the project tool."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt6 import QtCore

from . import config, dedup, exporter, features, inference, model_store
from . import project as project_module
from . import review as review_module
from .types import ReviewStoreData


class _BaseWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str, int, int, str)
    finished_ok = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.cancel_token = config.CancelToken()

    def cancel(self) -> None:
        self.cancel_token.set()

    def _emit_progress(self, stage, done, total, message) -> None:
        self.progress.emit(
            str(stage), int(done), int(total), str(message)
        )


class ImportWorker(_BaseWorker):
    def __init__(self, project_dir, dataset_dir, class_file, task, parent=None):
        super().__init__(parent)
        self.project_dir = project_dir
        self.dataset_dir = dataset_dir
        self.class_file = class_file
        self.task = task

    def run(self) -> None:
        try:
            project = project_module.Project.create(
                self.project_dir,
                self.dataset_dir,
                self.class_file,
                self.task,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            try:
                result = exporter.export_round0(
                    project,
                    progress=self._emit_progress,
                    cancel=self.cancel_token,
                )
            except config.ExportCancelled:
                raise
            except Exception as error:  # noqa: BLE001
                self.finished_ok.emit(
                    {
                        "project": project,
                        "export": None,
                        "export_error": str(error),
                    }
                )
                return
            self.finished_ok.emit(
                {"project": project, "export": result}
            )
        except config.ExportCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))


class Round0Worker(_BaseWorker):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project

    def run(self) -> None:
        try:
            result = exporter.export_round0(
                self.project,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            self.finished_ok.emit(result)
        except config.ExportCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))


class ModelImportWorker(_BaseWorker):
    def __init__(
        self, project, path, trained_on_round=None, note="", parent=None
    ):
        super().__init__(parent)
        self.project = project
        self.path = path
        self.trained_on_round = trained_on_round
        self.note = note

    def run(self) -> None:
        try:
            entry = model_store.import_model(
                self.project,
                self.path,
                trained_on_round=self.trained_on_round,
                note=self.note,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            self.finished_ok.emit(entry)
        except config.ExportCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))


class InferenceWorker(_BaseWorker):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.round_id = review_module.next_round_id(project)

    def run(self) -> None:
        try:
            items = review_module.pool_items(
                self.project,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            if not items:
                raise config.ProjectError(
                    "背景池没有可推理的图片（可能全部已选/已排除/已升级）"
                )
            self.round_id = review_module.next_round_id(self.project)
            self.project.data["current_round"] = int(self.round_id)
            self.project.set_status(config.STATUS_REVIEWING)
            ordered = [
                items[key]
                for key in sorted(items.keys(), key=config.natural_key)
            ]
            result = inference.run_inference(
                self.project,
                ordered,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            store = review_module.ReviewStore(
                self.project, self.round_id
            )
            model = self.project.active_model() or {}
            store.data.model_id = str(model.get("id") or "")
            store.data.model_sha256 = str(model.get("sha256") or "")
            for relpath, predictions in result["predictions"].items():
                store.ensure_image(relpath, predictions)
            store.save()
            self.project.save()
            self.finished_ok.emit(
                {
                    "round_id": int(self.round_id),
                    "review": store.data,
                    "model_info": result.get("model_info") or {},
                    "errors": result.get("errors") or {},
                }
            )
        except config.ExportCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))


class DedupWorker(_BaseWorker):
    def __init__(self, project, review_data, embedder=None, parent=None):
        super().__init__(parent)
        self.project = project
        self.review_data = review_data
        self.embedder = embedder

    def run(self) -> None:
        try:
            samples = review_module.fp_samples(
                self.project, self.review_data
            )
            info: Dict[str, Any] = {"dino": {}, "warnings": []}
            if samples:
                samples, info = features.extract_features(
                    self.project,
                    samples,
                    progress=self._emit_progress,
                    cancel=self.cancel_token,
                    embedder=self.embedder,
                )
            settings = self.project.settings
            groups = dedup.build_groups(
                samples,
                threshold=float(
                    settings.get("dedup_threshold")
                    or config.DEDUP_THRESHOLD
                ),
                knn=int(settings.get("dedup_knn") or config.DEDUP_KNN),
                same_class=bool(settings.get("dedup_same_class", True)),
            )
            self.finished_ok.emit(
                {
                    "samples": samples,
                    "groups": groups,
                    "info": info,
                }
            )
        except config.ExportCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))


class ExportWorker(_BaseWorker):
    def __init__(self, project, round_id, review_data, parent=None):
        super().__init__(parent)
        self.project = project
        self.round_id = int(round_id)
        self.review_data = review_data

    def run(self) -> None:
        try:
            result = exporter.export_mining_round(
                self.project,
                self.round_id,
                self.review_data.images,
                progress=self._emit_progress,
                cancel=self.cancel_token,
            )
            self.finished_ok.emit(result)
        except config.ExportCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001
            self.failed.emit(str(error))
